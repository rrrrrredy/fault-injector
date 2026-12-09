# Gain, Harm, and Scope in Coding-Agent Patch Review: Real-World Paired Evidence, Budget Interactions, and Pre-Write Gating Limits

[简体中文](README.zh-CN.md)

Paired coding-agent patch review with separate ledgers for issue-time gain, protected-behavior harm, and scope expansion. The public dataset contains a screened release subset and accompanying provenance pointers.

- [Preprint PDF](paper/main.pdf) and [LaTeX source](paper/main.tex)
- [Public dataset](https://huggingface.co/datasets/RedinGhost/fi-review-evidence) and [dataset card](huggingface/README.md)
- [Full-study aggregate numbers](article_aggregates.json) and [manifest](release_manifest.json)

[Zenodo preprint DOI](https://doi.org/10.5281/zenodo.25003384) · [GitHub repository](https://github.com/rrrrrredy/fault-injector) · [GitHub release paper-v1.0.0](https://github.com/rrrrrredy/fault-injector/releases/tag/paper-v1.0.0)

Compile the LaTeX source with TeX Live and BibTeX by running `latexmk -cd -pdf paper/main.tex` from this directory. Verify distribution files with `SHA256SUMS.txt`. The existing evaluation code is Apache-2.0 at [fault-injector](https://github.com/rrrrrredy/fault-injector). See [license and source boundary](LICENSES.md).
