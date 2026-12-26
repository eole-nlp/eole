"""Statistics calculation utility"""

import time
import math
import sys

from eole.utils.logging import logger


class Statistics(object):
    """
    Accumulator for loss statistics.
    Currently calculates:

    * accuracy
    * perplexity
    * elapsed time
    """

    def __init__(
        self,
        loss=0,
        auxloss=0,
        n_batchs=0,
        n_sents=0,
        n_tokens=0,
        n_correct=0,
        computed_metrics=None,
        data_stats=None,
        attention_entropy=0,
        n_attention_samples=0,
        mtp_loss=0.0,
        mtp_ntokens=0,
        loss_units=0,
        metric_weights=None,
        std_metrics=None,
    ):
        self.loss = loss
        self.auxloss = auxloss
        self.n_batchs = n_batchs
        self.n_sents = n_sents
        self.n_tokens = n_tokens
        self.n_correct = n_correct
        self.n_src_tokens = 0
        # Pair and policy losses count examples independently of token throughput.
        self.loss_units = loss_units
        self.computed_metrics = dict(computed_metrics or {})
        self.metric_weights = dict(metric_weights or {})
        self.std_metrics = dict(std_metrics or {})
        if loss_units:
            for name in self.computed_metrics:
                if name not in self.std_metrics:
                    self.metric_weights.setdefault(name, loss_units)
        self.data_stats = data_stats if data_stats is not None else {}
        self.attention_entropy = attention_entropy
        self.n_attention_samples = n_attention_samples
        self.mtp_loss = mtp_loss
        self.mtp_ntokens = mtp_ntokens
        self.start_time = time.time()

    @staticmethod
    def all_gather_stats(stat, max_size=4096):
        """
        Gather a `Statistics` object accross multiple process/nodes

        Args:
            stat(:obj:Statistics): the statistics object to gather
                accross all processes/nodes
            max_size(int): max buffer size to use

        Returns:
            `Statistics`, the update stats object
        """
        stats = Statistics.all_gather_stats_list([stat], max_size=max_size)
        return stats[0]

    @staticmethod
    def all_gather_stats_list(stat_list, max_size=4096):
        """
        Gather a `Statistics` list accross all processes/nodes

        Args:
            stat_list(list([`Statistics`])): list of statistics objects to
                gather accross all processes/nodes
            max_size(int): max buffer size to use

        Returns:
            our_stats(list([`Statistics`])): list of updated stats
        """
        from torch.distributed import get_rank
        from eole.utils.distributed import all_gather_list

        # Get a list of world_size lists with len(stat_list) Statistics objects
        all_stats = all_gather_list(stat_list, max_size=max_size)

        our_rank = get_rank()
        our_stats = all_stats[our_rank]
        for other_rank, stats in enumerate(all_stats):
            if other_rank == our_rank:
                continue
            for i, stat in enumerate(stats):
                our_stats[i].update(stat, update_n_src_tokens=True)
        return our_stats

    def update(self, stat, update_n_src_tokens=False):
        """
        Update statistics by suming values with another `Statistics` object

        Args:
            stat: another statistic object
            update_n_src_tokens(bool): whether to update (sum) `n_src_tokens`
                or not

        """
        self.loss += stat.loss
        self.auxloss += stat.auxloss
        self.n_batchs += stat.n_batchs
        self.n_sents += stat.n_sents
        self.n_tokens += stat.n_tokens
        self.n_correct += stat.n_correct
        self.attention_entropy += stat.attention_entropy
        self.n_attention_samples += stat.n_attention_samples
        self.mtp_loss += stat.mtp_loss
        self.mtp_ntokens += stat.mtp_ntokens
        self.loss_units += stat.loss_units
        self._merge_metrics(stat)
        for cid in stat.data_stats.keys():
            if cid in self.data_stats.keys():
                self.data_stats[cid]["count"] += stat.data_stats[cid]["count"]
            else:
                self.data_stats[cid] = {}
                self.data_stats[cid]["count"] = stat.data_stats[cid]["count"]
            self.data_stats[cid]["index"] = stat.data_stats[cid]["index"]

        if update_n_src_tokens:
            self.n_src_tokens += stat.n_src_tokens

    def _merge_metrics(self, stat):
        # Pool population variances before updating their corresponding means.
        for std, mean in stat.std_metrics.items():
            n = self.metric_weights.get(mean, 0)
            m = stat.metric_weights[mean]
            delta = stat.computed_metrics[mean] - self.computed_metrics.get(mean, 0)
            ss = n * self.computed_metrics.get(std, 0) ** 2 + m * stat.computed_metrics[std] ** 2
            self.computed_metrics[std] = math.sqrt((ss + delta**2 * n * m / (n + m)) / (n + m))
            self.std_metrics[std] = mean
        for name, value in stat.computed_metrics.items():
            if name in stat.std_metrics:
                continue
            weight = stat.metric_weights.get(name)
            if weight is not None:
                previous = self.metric_weights.get(name, 0)
                value = (self.computed_metrics.get(name, 0) * previous + value * weight) / (previous + weight)
                self.metric_weights[name] = previous + weight
            # Corpus scores and gauges are already reduced. Keep their latest value.
            self.computed_metrics[name] = value

    @property
    def has_token_loss(self):
        return bool(self.n_tokens and not self.loss_units)

    def scalars(self):
        """Snapshot of the metrics for this interval or validation set."""
        values = {}
        if self.has_token_loss:
            values.update(
                xent=self.xent(),
                ppl=self.ppl(),
                attention_entropy=self.avg_attention_entropy(),
                mtp_xent=self.mtp_xent(),
                accuracy=self.accuracy(),
            )
        elif self.loss_units or self.n_batchs:
            values["loss"] = self.loss / (self.loss_units or self.n_batchs)
        if self.n_tokens:
            values["tgtper"] = self.n_tokens / (self.elapsed_time() + 1e-5)
        values.update(self.computed_metrics)
        return values

    def computed_metric(self, metric):
        """check if metric(TER/BLEU) is computed and return it"""
        assert metric in self.computed_metrics, "Metric {} not found".format(metric)
        return self.computed_metrics[metric]

    def accuracy(self):
        """compute accuracy"""
        return 100 * (self.n_correct / self.n_tokens)

    def xent(self):
        """compute cross entropy"""
        return self.loss / self.n_tokens

    def aux_loss(self):
        return self.auxloss / self.n_sents

    def ppl(self):
        """compute perplexity"""
        return math.exp(min(self.loss / self.n_tokens, 100))

    def avg_attention_entropy(self):
        """compute average attention entropy"""
        if self.n_attention_samples > 0:
            return self.attention_entropy / self.n_attention_samples
        return 0.0

    def mtp_xent(self):
        """compute average MTP auxiliary loss per (valid) MTP token"""
        if self.mtp_ntokens > 0:
            return self.mtp_loss / self.mtp_ntokens
        return 0.0

    def elapsed_time(self):
        """compute elapsed time"""
        return time.time() - self.start_time

    def output(self, step, num_steps, learning_rate, start):
        """Write out statistics to stdout.

        Args:
           step (int): current step
           n_batch (int): total batches
           start (int): start time of step.
        """
        t = self.elapsed_time()
        step_fmt = "%2d" % step
        if num_steps > 0:
            step_fmt = "%s/%5d" % (step_fmt, num_steps)
        if not self.has_token_loss:
            fields = "; ".join(f"{key}: {value:.6g}" for key, value in self.scalars().items())
            logger.info("Step %s; %s; lr: %.2e", step_fmt, fields, learning_rate)
            return
        logger.info(
            (
                "Step %s; acc: %2.1f; ppl: %5.2f; xent: %2.2f; aux: %2.3f; "
                + "mtp: %2.3f; attn_ent: %2.3f; lr: %7.2e; sents: %7.0f; bsz: %4.0f/%4.0f/%2.0f; "
                + "%3.0f/%3.0f tok/s; %6.0f sec;"
            )
            % (
                step_fmt,
                self.accuracy(),
                self.ppl(),
                self.xent(),
                self.aux_loss(),
                self.mtp_xent(),
                self.avg_attention_entropy(),
                learning_rate,
                self.n_sents,
                self.n_src_tokens / self.n_batchs,
                self.n_tokens / self.n_batchs,
                self.n_sents / self.n_batchs,
                self.n_src_tokens / (t + 1e-5),
                self.n_tokens / (t + 1e-5),
                time.time() - start,
            )
            + "".join([" {}: {}".format(k, round(v, 2)) for k, v in self.computed_metrics.items()])
        )
        sys.stdout.flush()

    def log_tensorboard(self, prefix, writer, learning_rate, patience, step):
        """display statistics to tensorboard"""
        for name, value in self.scalars().items():
            writer.add_scalar(prefix + "/" + name, value, step)
        writer.add_scalar(prefix + "/lr", learning_rate, step)
        if patience is not None:
            writer.add_scalar(prefix + "/patience", patience, step)

    def log_trackio(self, prefix, learning_rate, patience, step):
        """Log statistics to trackio."""
        import trackio

        metrics = {f"{prefix}/{name}": value for name, value in self.scalars().items()}
        metrics[f"{prefix}/lr"] = learning_rate
        if patience is not None:
            metrics[f"{prefix}/patience"] = patience
        trackio.log(metrics, step=step)
