# Branch audit

The final public repository is intentionally simple:

| Branch | Role | Status |
| --- | --- | --- |
| `main` | canonical public reproduction audit | retained and default |

The original GitHub repository exposed only `main`, so no branch rename was
needed for this paper. The final GitHub readback must show exactly one remote
branch, `main`, with no `orx`, experiment, baseline, release, or private
publication branches.

The branch is a repository organization boundary, not a paper source
dependency. The pinned arXiv v2 source is stored under `source/arxiv-v2/` and
is verified by [`SOURCE_AUDIT.md`](SOURCE_AUDIT.md); it is not represented as a
Git branch or subtree.
