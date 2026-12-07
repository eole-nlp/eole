import torch
from torch.nn.functional import softmax
from eole.predict.speculative_sampling import apply_token_penalties
from eole.predict.decode_strategy import DecodeStrategy
from eole.utils.tensor_parallel import broadcast_from_rank_zero


def sample_topp(logits, top_p):
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=1)

    cumulative_probs = torch.cumsum(softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_keep = cumulative_probs.lt(top_p)

    # keep indices until overflowing p
    cumsum_mask = sorted_indices_to_keep.cumsum(dim=1)
    last_included = cumsum_mask[:, -1:]
    last_included.clamp_(0, sorted_indices_to_keep.size()[1] - 1)
    sorted_indices_to_keep = sorted_indices_to_keep.scatter_(1, last_included, 1)

    # Set all logits that are not in the top-p to -10000.
    # This puts the probabilities close to 0.
    keep_indices = sorted_indices_to_keep.scatter(
        1,
        sorted_indices,
        sorted_indices_to_keep,
    )
    return logits.masked_fill(~keep_indices, -10000)


def sample_topk(logits, top_k):
    top_values, _ = torch.topk(logits, top_k, dim=1)
    kth_best = top_values[:, -1].view([-1, 1])
    kth_best = kth_best.repeat([1, logits.shape[1]]).float()

    # Set all logits that are not in the top-k to -10000.
    # This puts the probabilities close to 0.
    ignore = torch.lt(logits, kth_best)
    return logits.masked_fill(ignore, -10000)


def sample_with_temperature(logits, temperature, top_k, top_p):
    """Select next tokens randomly from the top k possible next tokens.

    Samples from a categorical distribution over the ``top_k`` words using
    the category probabilities ``logits / temperature``.

    Args:
        logits (FloatTensor): Shaped ``(batch_size, vocab_size)``.
            These can be logits (``(-inf, inf)``) or log-probs (``(-inf, 0]``).
            (The distribution actually uses the log-probabilities
            ``logits - logits.logsumexp(-1)``, which equals the logits if
            they are log-probabilities summing to 1.)
        temperature (float): Used to scale down logits. The higher the
            value, the more likely it is that a non-max word will be
            sampled.
        top_k (int): This many words could potentially be chosen. The
            other logits are set to have probability 0.
        top_p (float): Keep most likely words until the cumulated
            probability is greater than p. If used with top_k: both
            conditions will be applied

    Returns:
        (LongTensor, FloatTensor):

        * topk_ids: Shaped ``(batch_size, 1)``. These are
          the sampled word indices in the output vocab.
        * topk_scores: Shaped ``(batch_size, 1)``. These
          are essentially ``(logits / temperature)[topk_ids]``.
    """

    if temperature == 0.0 or top_k == 1:
        # For temp=0.0, take the argmax to avoid divide-by-zero errors.
        # top_k=1 is also equivalent to argmax.
        topk_scores, topk_ids = logits.topk(1, dim=-1)
        if temperature > 0:
            topk_scores /= temperature
    else:
        logits = torch.div(logits, temperature)
        if top_p > 0:
            logits = sample_topp(logits, top_p)
        if top_k > 0:
            logits = sample_topk(logits, top_k)
        dist = torch.distributions.Categorical(logits=logits)
        topk_ids = dist.sample().view(-1, 1)
        topk_scores = logits.gather(dim=1, index=topk_ids)
    return topk_ids, topk_scores


class GreedySearch(DecodeStrategy):
    """Select next tokens randomly from the top k possible next tokens.

    The ``scores`` attribute's lists are the score, after applying temperature,
    of the final prediction (either EOS or the final token in the event
    that ``max_length`` is reached)

    Args:
        pad (int): See base.
        bos (int): See base.
        eos (int): See base.
        unk (int): See base.
        start (int): See base.
        n_best (int): Don't stop until at least this many beams have
            reached EOS.
        batch_size (int): See base.
        global_scorer (eole.predict.GNMTGlobalScorer): Scorer instance.
        min_length (int): See base.
        max_length (int): See base.
        ban_unk_token (Boolean): See base.
        block_ngram_repeat (int): See base.
        exclusion_tokens (set[int]): See base.
        return_attention (bool): See base.
        max_length (int): See base.
        temperature (float): See
            :func:`~eole.predict.greedy_search.sample_with_temperature()`.
        top_k (int): See
            :func:`~eole.predict.greedy_search.sample_with_temperature()`.
        top_p (float): See
            :func:`~eole.predict.greedy_search.sample_with_temperature()`.
        beam_size (int): Number of beams to use.
    """

    def __init__(
        self,
        pad,
        bos,
        eos,
        unk,
        start,
        n_best,
        batch_size,
        global_scorer,
        min_length,
        block_ngram_repeat,
        exclusion_tokens,
        return_attention,
        max_length,
        temperature,
        top_k,
        top_p,
        beam_size,
        ban_unk_token,
        add_estimator=False,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    ):
        super(GreedySearch, self).__init__(
            pad,
            bos,
            eos,
            unk,
            start,
            batch_size,
            beam_size,
            global_scorer,
            min_length,
            block_ngram_repeat,
            exclusion_tokens,
            return_attention,
            max_length,
            ban_unk_token,
            add_estimator,
        )
        self.presence_penalty = presence_penalty
        self.frequency_penalty = frequency_penalty
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.topk_scores = None
        self.beam_size = beam_size
        self.n_best = n_best
        if add_estimator:
            self.num_hyp = self.beam_size
        else:
            self.num_hyp = self.n_best

        self.sequence_finished = None  # (batch_size * beam_size,) boolean tensor

    def initialize(self, enc_out, src_len, device=None, target_prefix=None):
        """Initialize for decoding."""
        fn_tile, enc_out, target_prefix = self.initialize_tile(enc_out, src_len, target_prefix)
        if device is None:
            device = self.get_device_from_enc_out(enc_out)

        self.eos_t = torch.tensor(self.eos).to(device)
        super(GreedySearch, self).initialize(device, target_prefix)
        # Keep the original forced-prefix mask even after target_prefix stops
        # being reordered: it is needed throughout generation for penalties.
        self._penalty_forced_prefix = (
            self.target_prefix.ne(self.pad) & ~torch.isin(self.target_prefix, self.eos_t)
            if self.target_prefix is not None
            else None
        )
        self.select_indices = torch.arange(self.batch_size * self.beam_size, dtype=torch.long, device=device)
        self.original_batch_idx = fn_tile(torch.arange(self.batch_size, dtype=torch.long, device=device))
        self.beams_scores = torch.zeros((self.batch_size * self.beam_size, 1), dtype=torch.float, device=device)
        self.sequence_finished = torch.zeros(self.batch_size * self.beam_size, dtype=torch.bool, device=device)
        return fn_tile, enc_out

    @property
    def current_predictions(self):
        return self.alive_seq[:, -1]

    @property
    def batch_offset(self):
        return self.select_indices

    def _pick(self, log_probs):
        """Function used to pick next tokens.

        Args:
            log_probs (FloatTensor): ``(batch_size, vocab_size)``.
        """
        # maybe fix some prediction at this step by modifying log_probs
        log_probs = self.target_prefixing(log_probs)

        if self.static_batch_size:
            sequence_finished_expanded = self.sequence_finished.unsqueeze(1).expand_as(log_probs)
            log_probs = log_probs.masked_fill(sequence_finished_expanded, -65504)

        history = self.alive_seq[:, 1:]
        history_mask = None
        if self.presence_penalty or self.frequency_penalty:
            history_mask = history.ne(self.pad)
            if self._penalty_forced_prefix is not None:
                width = min(history.size(1), self._penalty_forced_prefix.size(1))
                history_mask[:, :width] &= ~self._penalty_forced_prefix[:, :width]
        sampling_scores = apply_token_penalties(
            log_probs, history, self.presence_penalty, self.frequency_penalty, history_mask
        )
        topk_ids, topk_scores = sample_with_temperature(sampling_scores, self.temperature, self.top_k, self.top_p)

        broadcast_from_rank_zero(topk_ids, self.parallel_gpu)
        return topk_ids, topk_scores

    def align_select_indices(self):
        nb_finished_beams = len(self.is_finished_list) - self.select_indices.size(0)
        if nb_finished_beams:
            self.select_indices = torch.arange(
                self.select_indices.size(0),
                dtype=torch.long,
                device=self.select_indices.device,
            )

    def advance(self, log_probs, attn):
        """Select next tokens randomly from the top k possible next tokens.

        Args:
            log_probs (FloatTensor): Shaped ``(batch_size, vocab_size)``.
                These can be logits (``(-inf, inf)``) or log-probs
                (``(-inf, 0]``). (The distribution actually uses the
                log-probabilities ``logits - logits.logsumexp(-1)``,
                which equals the logits if they are log-probabilities summing
                to 1.)
            attn (FloatTensor): Shaped ``(1, B, inp_seq_len)``.
        """
        self.align_select_indices()

        self.ensure_min_length(log_probs)
        self.ensure_unk_removed(log_probs)
        self.block_ngram_repeats(log_probs)

        topk_ids, self.topk_scores = self._pick(log_probs)
        step = len(self)
        raw_log_prob = log_probs.gather(dim=1, index=topk_ids)
        broadcast_from_rank_zero(raw_log_prob, self.parallel_gpu)
        if self.static_batch_size:
            self.beams_scores = torch.where(
                self.sequence_finished.unsqueeze(1),
                self.beams_scores,
                self.beams_scores + raw_log_prob,
            )
        else:
            self.beams_scores += raw_log_prob
        if self._prefix_len > 0 and step == self._prefix_len:
            self.beams_scores.zero_()

        self.is_finished_list = torch.isin(topk_ids, self.eos_t).tolist()

        self.alive_seq = torch.cat([self.alive_seq, topk_ids], -1)
        if self.return_attention:
            if self.alive_attn is None:
                self.alive_attn = attn
            else:
                self.alive_attn = torch.cat([self.alive_attn, attn], 1)
        self.ensure_max_length()

    def update_finished(self):
        """Finalize scores and predictions."""
        # shape: (sum(~ self.is_finished), 1)
        step = len(self)

        length_penalty = self.global_scorer.length_penalty(step, alpha=self.global_scorer.alpha)
        for b in [i for i, fin in enumerate(self.is_finished_list) if fin[0]]:

            if self.static_batch_size and self.sequence_finished[b]:
                # Already processed this sequence
                continue

            # Mark as finished
            self.sequence_finished[b] = True

            # Map flat sequence index to original batch index
            # Example: batch_size=2, beam_size=3
            #   b=0,1,2 → b_orig=0
            #   b=3,4,5 → b_orig=1
            b_orig = self.original_batch_idx[b]
            score = self.beams_scores[b, 0] / length_penalty
            pred = self.alive_seq[b, 1:]
            attention = (
                self.alive_attn[
                    b,
                    :,
                    : self.src_len[b],
                ]
                if self.alive_attn is not None
                else []
            )
            self.hypotheses[b_orig].append(
                (
                    score,
                    pred,
                    attention,
                    step - 1 - self._prefix_len,
                )
            )

        if self.static_batch_size:
            self.done = self.sequence_finished.all().item()
        else:
            non_finished_batch = [b for b, fin in enumerate(self.is_finished_list) if not fin[0]]
            self.done = len(non_finished_batch) == 0

        if self.done:
            for b in range(self.batch_size):
                best_hyp = sorted(self.hypotheses[b], key=lambda x: x[0], reverse=True)[: self.num_hyp]
                for score, pred, attn, ntok in best_hyp:
                    self.scores[b].append(score)
                    self.predictions[b].append(pred)
                    self.attention[b].append(attn)
                    self.n_text_tokens[b].append(ntok)
            return

        if not self.static_batch_size:
            self.select_indices = torch.tensor(non_finished_batch, device=self.alive_seq.device)
            self.alive_seq = self.alive_seq[self.select_indices]
            if self._penalty_forced_prefix is not None:
                self._penalty_forced_prefix = self._penalty_forced_prefix[self.select_indices]
            self.beams_scores = self.beams_scores[self.select_indices]
            self.src_len = self.src_len[self.select_indices]
            if self.alive_attn is not None:
                self.alive_attn = self.alive_attn[self.select_indices]
            self.original_batch_idx = self.original_batch_idx[self.select_indices]
            self.maybe_update_target_prefix(self.select_indices)


class GreedySearchLM(GreedySearch):
    def update_finished(self):
        super(GreedySearchLM, self).update_finished()

    def advance_speculative(self, token_ids, log_probs, count, finished):
        """Append an already-verified greedy or sampled token chunk in one state update.

        Tokens have already been selected from the target distribution.
        Avoid calling ``advance``
        once per token: that method materializes an EOS tensor as a Python
        list on every call, synchronizing the GPU repeatedly.
        """
        token_ids = token_ids[:, :count]
        selected_log_probs = log_probs[:, :count, :].gather(2, token_ids.unsqueeze(-1)).squeeze(-1)
        broadcast_from_rank_zero(selected_log_probs, self.parallel_gpu)
        self.beams_scores += selected_log_probs.sum(dim=1, keepdim=True)
        self.alive_seq = torch.cat([self.alive_seq, token_ids], dim=1)
        self.topk_scores = selected_log_probs[:, -1:]
        self.is_finished_list = [[finished]]
        self.src_len += count
        self.ensure_max_length()
        return token_ids

    def initialize(self, src, src_len, device=None, target_prefix=None):
        """Initialize for decoding."""

        if device is None:
            device = src.device
        self.eos_t = torch.tensor(self.eos).to(device)
        fn_tile, _ = super(GreedySearchLM, self).initialize(None, src_len, device, target_prefix)

        return fn_tile, src

    def enable_fast_greedy(self):
        """Reserve request-local history for unconstrained single-sequence decoding.

        The fast path replaces ``advance`` only where that call is a plain argmax
        with no reshaping: one sequence, one beam, no prefix, no sampled
        penalties, no attention output. It keeps the token history in one
        preallocated buffer so each step is an in-place write instead of a
        ``torch.cat``. ``eole/tests/test_greedy_search.py`` pins step-by-step
        equivalence with ``advance``, and the caller applies the same guard.
        """
        if self.beam_size != 1 or self.parallel_paths != 1 or self.return_attention or self.target_prefix is not None:
            raise ValueError("Fast greedy decoding requires one beam, no prefix and no attention output")
        self._greedy_tokens = self.alive_seq.new_empty((1, self.alive_seq.size(1) + self.max_length))
        self._greedy_tokens[:, : self.alive_seq.size(1)].copy_(self.alive_seq)
        self._greedy_length = self.alive_seq.size(1)
        self._deferred_feedback = False
        self._pending_tokens = 0

    def enable_deferred_feedback(self):
        """Keep token feedback on device so the host can enqueue decode graphs ahead.

        Single-sequence graphed decoding feeds the next step from the device-side
        token buffer, so the host never needs the sampled ID to launch the next
        graph. Deferring the host read removes the per-step cudaStreamSynchronize;
        ``drain_feedback`` materializes pending tokens in one sync per interval.
        """
        self._deferred_feedback = True
        self._pending_tokens = 0
        self._steps_since_drain = 0
        # A per-step score copy: rollback after a late EOS needs it.
        self._pending_scores = self._greedy_tokens.new_empty((1, self._greedy_tokens.size(1)), dtype=torch.float32)

    def drain_feedback(self):
        """Materialize pending sampled tokens with a single host sync.

        Returns the host tokens up to and including the first EOS. In that case
        the history, score and position accounting are rolled back so they match
        eager per-step termination, and ``is_finished_list`` is set for the
        caller's update_finished.
        """
        pending = self._pending_tokens
        self._pending_tokens = 0
        self._steps_since_drain = 0
        if not pending:
            return []
        start = self._greedy_length - pending
        # Read the reserved history slot: the sampled ID tensors alias the graph's
        # static output buffer and would all show the latest token.
        tokens = self._greedy_tokens[:, start : self._greedy_length].reshape(-1).to("cpu", non_blocking=False).tolist()
        eos = set(self.eos)
        first_eos = next((i for i, t in enumerate(tokens) if t in eos), None)
        if first_eos is None:
            return tokens
        extra = len(tokens) - 1 - first_eos
        if extra:
            self.beams_scores.sub_(
                self._pending_scores[:, start + first_eos + 1 : start + len(tokens)].sum(dim=1, keepdim=True)
            )
            if torch.is_tensor(self.src_len):
                self.src_len.sub_(extra)
            else:
                self.src_len = self.src_len - extra
        self._greedy_length = start + first_eos + 1
        self.alive_seq = self._greedy_tokens[:, : self._greedy_length]
        self.is_finished_list = [[True]]
        return tokens[: first_eos + 1]

    def _advance_fast_greedy(self, log_probs):
        ids = log_probs.argmax(-1, keepdim=True)
        self.advance_greedy_selection(ids, log_probs.gather(1, ids))

    def advance_greedy_selection(self, ids, score):
        """Apply an already selected token and return its host ID for streaming.

        ``advance`` reaches the same state by selecting on the host; this entry
        point exists so a graphed decoder can hand over ``(ids, scores)``
        without a second host read. In deferred-feedback mode the host ID is not
        materialized either: the step is recorded for ``drain_feedback`` and
        None is returned.
        """
        self.topk_scores = score / self.temperature if self.temperature > 0 else score
        self.beams_scores.add_(score)
        slot = self._greedy_length
        self._greedy_tokens[:, slot : slot + 1].copy_(ids)
        self._greedy_length += 1
        self.alive_seq = self._greedy_tokens[:, : self._greedy_length]
        if getattr(self, "_deferred_feedback", False):
            self._pending_scores[:, slot : slot + 1].copy_(score)
            self._pending_tokens += 1
            token = None
            self.is_finished_list = [[False]]  # decided on drain
        else:
            token = int(ids.item())
            self.is_finished_list = [[token in self.eos]]
        self.src_len += 1
        self.ensure_max_length()
        return token

    def advance(self, log_probs, attn):
        if getattr(self, "_greedy_tokens", None) is not None:
            self._advance_fast_greedy(log_probs)
            return
        super(GreedySearchLM, self).advance(log_probs, attn)

        # in LM task src_len is associated with currently generated src
        # and therefore needs to follow the generation
        self.src_len += 1
