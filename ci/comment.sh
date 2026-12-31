#!/usr/bin/env bash
# 在 PR 下面贴结果表。同一个 PR 只留一条，再次运行时更新它。没有写权限时（例如来自复刻仓库的 PR）只留在运行摘要里
set -uo pipefail
api=repos/$GITHUB_REPOSITORY/issues; body=$RUNNER_TEMP/preflight/comment.md
old=$(gh api "$api/$PR/comments" --paginate --jq '.[] | select(.body | startswith("<!-- triton-preflight -->")) | .id' | head -n 1)
if [ -n "$old" ]; then gh api -X PATCH "$api/comments/$old" -F body=@"$body" --silent; else gh api "$api/$PR/comments" -F body=@"$body" --silent; fi || echo "::notice::没有写评论的权限，结果表在本次运行的摘要里"
