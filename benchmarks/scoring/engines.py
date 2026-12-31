"""One resident model per run. Each call includes tokenization and score transfer."""

from types import SimpleNamespace


def native(args, dtype):
    from eole.scorers.eole_comet import EoleCometScorer, EoleCometKiwiScorer, EoleXCometScorer
    from eole.scorers.eole_metricx import EoleMetricXScorer, EoleMetricXQEScorer
    from eole.scorers.model_scorer import (
        build_segment_rows,
        build_scorer_sentencepiece_transform,
        build_template_inputs,
        encode_scorer_inputs,
    )

    cls = {
        "comet": EoleCometScorer,
        "kiwi": EoleCometKiwiScorer,
        "xcomet": EoleXCometScorer,
        "metricx": EoleMetricXScorer,
        "metricx-qe": EoleMetricXQEScorer,
    }[args.metric]
    scorer = cls(
        SimpleNamespace(
            comet_device=args.device, metricx_device=args.device, comet_compute_dtype=dtype, metricx_compute_dtype=dtype
        )
    )
    model = scorer._load_model(args.model)
    scorer._validate_family(model)
    metricx = args.metric.startswith("metricx")
    tokenizer = (
        build_scorer_sentencepiece_transform(model, args.model)
        if metricx
        else scorer._build_sp_transform(model, args.model)
    )

    def predict(batch):
        src = [x["src"] for x in batch]
        mt = [x["mt"] for x in batch]
        ref = [x["ref"] for x in batch] if "ref" in batch[0] else None
        if metricx:
            texts = build_template_inputs(src, mt, ref, model.input_templates, input_mode=scorer.input_mode)
            rows = [{"input_ids": ids} for ids in encode_scorer_inputs(texts, tokenizer, model)]
        else:
            rows = build_segment_rows(mt, src, ref, tokenizer, model, encode_texts_fn=scorer._encode_texts)
        return model.predict_scores(rows).tolist()

    return predict


def upstream(args, dtype):
    if args.metric.startswith("metricx"):
        from metricx24.models import MT5ForRegression
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        model = MT5ForRegression.from_pretrained(args.model, torch_dtype=dtype).to(args.device).eval()

        def predict(batch):
            texts = [
                f"source: {x['src']} candidate: {x['mt']}" + (f" reference: {x['ref']}" if "ref" in x else "")
                for x in batch
            ]
            # MetricX-24 removes the final token after truncation, before padding.
            ids = tokenizer(texts, truncation=True, max_length=args.max_length)["input_ids"]
            inputs = tokenizer.pad({"input_ids": [row[:-1] for row in ids]}, return_tensors="pt")
            return model(**inputs.to(args.device)).predictions.tolist()

    else:
        from comet import load_from_checkpoint

        model = load_from_checkpoint(args.model).to(device=args.device, dtype=dtype).eval()

        def predict(batch):
            inputs = model.prepare_sample(batch, stage="predict")
            inputs = model.transfer_batch_to_device(inputs, model.device, 0)
            return model.predict_step(inputs, 0).scores.tolist()

    return predict
