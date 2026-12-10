# SPDX-License-Identifier: Apache-2.0
"""Replay a fixed-size drafter context projection for arbitrarily long prompt chunks."""
import torch


class DraftContextGraph:
    def __init__(self, proposer, chunk_size=512, small_size=32):
        self.proposer = proposer
        self.size = min(chunk_size, proposer.max_num_tokens)
        self.small_size = min(small_size, self.size)
        # ROCm: a graph at the most requests a step can run (a step without drafts writes one context row a
        # request), so those steps do not pad to small_size rows
        self.tiny_size = (min(max(1, int(getattr(proposer, 'max_num_reqs', 0) or 0)), self.small_size)
                          if torch.version.hip else self.small_size)
        self.features = proposer.hidden_states.new_zeros((self.size, proposer.hidden_states.shape[-1]))
        self.positions = proposer.context_positions.new_zeros(self.size)
        self.slots = proposer._context_slot_mappings.new_full((proposer._context_slot_mappings.shape[0], self.size), -1)
        self.graph = None
        self.small_graph = None
        self.tiny_graph = None

    def _capture_size(self, n):
        p = self.proposer
        layer_groups = p._layer_group_idx
        slots_n = self.slots[:, :n]
        slots = slots_n[0] if layer_groups is None else [slots_n[i] for i in layer_groups]
        feat_n = self.features[:n]
        pos_n = self.positions[:n]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(self.features.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                p.model.precompute_and_store_context_kv(feat_n, pos_n, slots)
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(graph, stream=stream):
                p.model.precompute_and_store_context_kv(feat_n, pos_n, slots)
        return graph

    def capture(self):
        self.graph = self._capture_size(self.size)
        if self.small_size < self.size:
            self.small_graph = self._capture_size(self.small_size)
        if self.tiny_size < self.small_size:
            self.tiny_graph = self._capture_size(self.tiny_size)

    def replay(self, start, end, observer=None):
        if self.graph is None:
            if observer is not None:
                observer.draft_fallback('No captured drafter context projection')
            raise RuntimeError('No captured drafter context projection')
        p = self.proposer
        total = end - start
        if total <= 0:
            return
        if self.tiny_graph is not None and total <= self.tiny_size:
            self.features[:total].copy_(p.hidden_states[start:end])
            self.positions[:total].copy_(p.context_positions[start:end])
            self.slots[:, :total].copy_(p._context_slot_mappings[:, start:end])
            if total < self.tiny_size:
                self.slots[:, total:self.tiny_size].fill_(-1)
            self.tiny_graph.replay()
            if observer is not None:
                observer.draft_replayed()
            return
        if self.small_graph is not None and total <= self.small_size:
            self.features[:total].copy_(p.hidden_states[start:end])
            self.positions[:total].copy_(p.context_positions[start:end])
            self.slots[:, :total].copy_(p._context_slot_mappings[:, start:end])
            if total < self.small_size:
                self.slots[:, total:self.small_size].fill_(-1)
            self.small_graph.replay()
            if observer is not None:
                observer.draft_replayed()
            return
        for i in range(start, end, self.size):
            stop = min(i + self.size, end)
            n = stop - i
            self.features[:n].copy_(p.hidden_states[i:stop])
            self.positions[:n].copy_(p.context_positions[i:stop])
            self.slots[:, :n].copy_(p._context_slot_mappings[:, i:stop])
            if n < self.size:
                self.slots[:, n:self.size].fill_(-1)
            self.graph.replay()
            if observer is not None:
                observer.draft_replayed()
