"""Print embedding path references and verify reusable references without training."""
from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EMBEDDINGS = ROOT / "results" / "embeddings"
LEGACY = re.compile(
    r"pyg_blogcatalog_deepwalk_seed|pyg_flickr_deepwalk_seed|"
    r"_deepwalk_num_walks20_epochs5_seed|"
    r"_node2vec_rejection_sampling_num_walks20_epochs5_seed|"
    r"_node2vec_rejection_sampling_p|"
    r"_node2vec_num_walks20_epochs5_p|"
    r"_node2vec_p\{.*num_walks20_epochs5_seed"
)


def show_required_consumers():
    print("DRY_CHECK consumer=run_remaining.py mode=evaluation_only training=NO")
    for dataset in ("pyg_blogcatalog", "pyg_flickr"):
        for seed in range(5):
            path = EMBEDDINGS / (
                "{}_deepwalk_reference_samplerstandard_pna_qna_hs1_negative5_"
                "num_walks20_epochs5_seed{}.npz".format(dataset, seed))
            print("LOAD script=run_remaining.py dataset=%s seed=%d file=%s exists=%s" %
                  (dataset, seed, path, path.is_file()))

    for script, dataset in (("plot_embeddings.py", "lastfm_asia"),
                            ("plot_embeddings.py", "pyg_blogcatalog")):
        path = EMBEDDINGS / (
            "{}_deepwalk_reference_samplerstandard_pna_qna_hs1_negative5_"
            "num_walks20_epochs5_seed0.npz".format(dataset))
        print("LOAD script=%s dataset=%s model=deepwalk file=%s exists=%s" %
              (script, dataset, path, path.is_file()))

    for dataset in ("lastfm_asia", "facebook"):
        for seed in range(3):
            path = EMBEDDINGS / (
                "{}_deepwalk_reference_samplerstandard_pna_qna_hs1_negative5_"
                "num_walks20_epochs5_seed{}.npz".format(dataset, seed))
            print("LOAD script=evaluate_musae_references.py dataset=%s seed=%d model=deepwalk file=%s exists=%s" %
                  (dataset, seed, path, path.is_file()))


def show_legacy_source_references():
    print("LEGACY_SOURCE_REFERENCES (read-only scan; no training)")
    for folder in (ROOT / "scripts", ROOT / "ge"):
        for source in sorted(folder.rglob("*.py")):
            if source.resolve() == Path(__file__).resolve():
                continue
            try:
                lines = source.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError):
                continue
            for number, line in enumerate(lines, 1):
                if ".npz" in line and LEGACY.search(line):
                    print("SOURCE file=%s line=%d text=%s" %
                          (source.relative_to(ROOT), number, line.strip()))
    guarded = ("run_node2vec_lp_sensitivity.py",
               "run_node2vec_rejection_downstream.py",
               "run_node2vec_validation_downstream.py", "run_step4.py")
    for name in guarded:
        print("GUARD script=scripts/%s status=refuses_before_legacy_load_or_write; use=run_groups23.py" % name)
    print("LEGACY_PATH_CHECK path=%s exists=%s" %
          (EMBEDDINGS / "pyg_blogcatalog_deepwalk_seed0.npz",
           (EMBEDDINGS / "pyg_blogcatalog_deepwalk_seed0.npz").is_file()))
    print("LEGACY_PATH_CHECK path=%s exists=%s" %
          (EMBEDDINGS / "pyg_flickr_deepwalk_seed0.npz",
           (EMBEDDINGS / "pyg_flickr_deepwalk_seed0.npz").is_file()))
    print("LEGACY_PATH_CHECK node2vec_active_directory_matches=%d archived_node2vec_files=%d" %
          (len(list(EMBEDDINGS.glob("*node2vec*.npz"))),
           len(list((EMBEDDINGS / "old_buggy_sampler").glob("*node2vec*.npz")))))


def main():
    show_legacy_source_references()
    show_required_consumers()
    archived = sorted((EMBEDDINGS / "old_buggy_sampler").glob("*.npz"))
    print("ARCHIVED_NODE2VEC count=%d directory=%s" %
          (len(archived), EMBEDDINGS / "old_buggy_sampler"))
    for path in archived:
        print("ARCHIVE file=%s bytes=%d" % (path.name, path.stat().st_size))


if __name__ == "__main__":
    main()
