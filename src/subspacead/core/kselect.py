import math
import random
import logging

import numpy as np
from PIL import Image
from tqdm import tqdm

from subspacead.core.pca import PCAModel
from subspacead.post_process.scoring import (
    _calculate_pca_scores,
    aggregate_image_score,
)

def _cutpaste(
    img: Image.Image, rng: random.Random, scale_lo: float, scale_hi: float
) -> Image.Image:
    w, h = img.size
    pw = min(max(4, int(w * rng.uniform(scale_lo, scale_hi))), w)
    ph = min(max(4, int(h * rng.uniform(scale_lo, scale_hi))), h)
    x1 = rng.randint(0, w - pw)
    y1 = rng.randint(0, h - ph)
    patch = img.crop((x1, y1, x1 + pw, y1 + ph))
    x2 = rng.randint(0, w - pw)
    y2 = rng.randint(0, h - ph)
    out = img.copy()
    out.paste(patch, (x2, y2))
    return out

def _proxy_auroc(normal_scores: np.ndarray, pseudo_scores: np.ndarray) -> float:
    scores = np.concatenate([normal_scores, pseudo_scores])
    labels = np.concatenate(
        [
            np.zeros(normal_scores.shape[0], dtype=np.int64),
            np.ones(pseudo_scores.shape[0], dtype=np.int64),
        ]
    )
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.shape[0], dtype=np.float64)
    ranks[order] = np.arange(1, scores.shape[0] + 1)
    n_pos = int(labels.sum())
    n_neg = int(labels.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    sum_pos = float(ranks[labels == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

def _slice_params(base_params: dict, k: int) -> dict:
    params = dict(base_params)
    params["components"] = base_params["components"][:, :k]
    params["eigvals"] = base_params["eigvals"][:k]
    params["sqrt_eig"] = np.sqrt(params["eigvals"] + base_params["eps"])
    params["k"] = k
    params["cov_Z_inv"] = np.diag(1.0 / (params["eigvals"] + base_params["eps"]))
    return params

def select_ev_with_pseudo_anomalies(
    extractor,
    train_paths,
    aug_transform,
    feature_generator,
    num_batches,
    feature_dim,
    layers,
    grouped_layers,
    args,
    tokens_per_image,
):
    logging.info("Collecting normal features for pseudo-anomaly EV selection...")
    normal_feats = np.concatenate(
        list(
            tqdm(
                feature_generator(),
                total=num_batches,
                desc="Feature Collection (pseudo-select)",
            )
        )
    )
    total_tokens = normal_feats.shape[0]

    rng = random.Random(args.seed)
    scale_lo, scale_hi = (float(x) for x in str(args.pseudo_patch_scale).split(","))
    pseudo_imgs = []
    for path in train_paths:
        img = Image.open(path).convert("RGB")
        for _ in range(args.pseudo_count):
            img_aug = aug_transform(img) if aug_transform is not None else img
            pseudo_imgs.append(_cutpaste(img_aug, rng, scale_lo, scale_hi))

    pseudo_list = []
    for i in range(0, len(pseudo_imgs), args.batch_size):
        batch = pseudo_imgs[i : i + args.batch_size]
        tokens_batch, _, _ = extractor.extract_tokens(
            batch,
            args.image_res,
            layers,
            args.agg_method,
            grouped_layers,
            args.docrop,
            use_clahe=args.use_clahe,
            dino_saliency_layer=args.dino_saliency_layer,
        )
        pseudo_list.append(tokens_batch.reshape(-1, feature_dim))
    pseudo_feats = np.concatenate(pseudo_list)
    logging.info(
        f"Pseudo-select: {normal_feats.shape[0]} normal tokens vs "
        f"{pseudo_feats.shape[0]} pseudo-anomaly tokens."
    )

    num_normal_imgs = len(train_paths) * ((1 + args.aug_count) if aug_transform else 1)
    if normal_feats.shape[0] % num_normal_imgs != 0:
        raise ValueError(
            f"Normal tokens ({normal_feats.shape[0]}) not divisible by "
            f"image count ({num_normal_imgs}); image-level proxy scoring requires uniform token counts."
        )
    tpi = normal_feats.shape[0] // num_normal_imgs
    if tokens_per_image is not None and tpi != tokens_per_image:
        raise ValueError(
            f"Resolved tokens-per-image ({tpi}) does not match expected ({tokens_per_image})."
        )
    n_img_feats = normal_feats.reshape(num_normal_imgs, tpi, feature_dim)
    p_img_feats = pseudo_feats.reshape(pseudo_feats.shape[0] // tpi, tpi, feature_dim)

    n_hold = max(2, min(num_normal_imgs // 5, num_normal_imgs - 2))
    heldin_feats = n_img_feats[: num_normal_imgs - n_hold].reshape(-1, feature_dim)
    heldout_feats = n_img_feats[num_normal_imgs - n_hold :]
    logging.info(
        f"Pseudo-select: PCA fit on {num_normal_imgs - n_hold} held-in images "
        f"({heldin_feats.shape[0]} tokens); proxy AUROC on {n_hold} held-out normal "
        f"images (out-of-sample) vs {p_img_feats.shape[0]} pseudo-anomaly images."
    )

    chunk = 4096

    def mem_generator():
        for i in range(0, heldin_feats.shape[0], chunk):
            yield heldin_feats[i : i + chunk]

    num_batches_mem = math.ceil(heldin_feats.shape[0] / chunk)
    fit_model = PCAModel(k=None, ev=None, whiten=args.whiten, k_method="pseudo")
    base_params = fit_model.fit(
        mem_generator, feature_dim, heldin_feats.shape[0], num_batches_mem
    )

    ev_grid = [float(x.strip()) for x in args.pseudo_ev_grid.split(",") if x.strip()]
    cum = np.cumsum(base_params["eigvals"]) / np.sum(base_params["eigvals"])

    results = []
    for ev in ev_grid:
        k = min(int(np.searchsorted(cum, ev) + 1), base_params["components"].shape[1])
        params = _slice_params(base_params, k)
        n_img_scores = []
        for img_tokens in heldout_feats:
            tok = _calculate_pca_scores(img_tokens, params, args.score_method, args.drop_k)
            n_img_scores.append(aggregate_image_score(tok, args.img_score_agg))
        p_img_scores = []
        for img_tokens in p_img_feats:
            tok = _calculate_pca_scores(img_tokens, params, args.score_method, args.drop_k)
            p_img_scores.append(aggregate_image_score(tok, args.img_score_agg))
        auroc = _proxy_auroc(
            np.asarray(n_img_scores), np.asarray(p_img_scores)
        )
        n_arr = np.asarray(n_img_scores, dtype=np.float64)
        p_arr = np.asarray(p_img_scores, dtype=np.float64)
        dprime = (p_arr.mean() - n_arr.mean()) / (n_arr.std() + 1e-12)
        logging.info(
            f"[pseudo-select] ev={ev:.3f} -> k={k}, image-level proxy AUROC={auroc:.4f}, d-prime={dprime:.4f}"
        )
        results.append(
            {"ev": ev, "k": k, "proxy_auroc": float(auroc), "dprime": float(dprime)}
        )

    tau = args.pseudo_auroc_tau
    feasible = [r for r in results if r["proxy_auroc"] >= tau]
    if feasible:
        chosen = max(feasible, key=lambda r: r["dprime"])
        logging.info(
            f"[pseudo-select] constraint mode: max d-prime among candidates with "
            f"proxy AUROC >= {tau:.2f} -> ev={chosen['ev']:.3f} "
            f"(k={chosen['k']}, AUROC={chosen['proxy_auroc']:.4f}, d-prime={chosen['dprime']:.4f})"
        )
    else:
        chosen = max(results, key=lambda r: r["dprime"])
        logging.warning(
            f"[pseudo-select] no candidate reaches proxy AUROC >= {tau:.2f}; "
            f"falling back to argmax d-prime -> ev={chosen['ev']:.3f} "
            f"(k={chosen['k']}, AUROC={chosen['proxy_auroc']:.4f}, d-prime={chosen['dprime']:.4f})"
        )
    best_ev, best_auroc, best_k = chosen["ev"], chosen["proxy_auroc"], chosen["k"]

    if best_ev in (ev_grid[0], ev_grid[-1]):
        logging.warning(
            f"[pseudo-select] best ev={best_ev} is at the grid boundary; "
            "consider widening --pseudo_ev_grid."
        )

    logging.info(
            f"[pseudo-select] best: ev={best_ev:.3f} (k={best_k}, image-level proxy AUROC={best_auroc:.4f})"
        )
    return best_ev, results
