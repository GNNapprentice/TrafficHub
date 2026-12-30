#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
repo=GNNapprentice/TrafficHub
[[ "$(gh api user --jq .login)" == GNNapprentice ]] || { echo "Sign in as GNNapprentice."; exit 1; }
[[ "$(gh repo view "$repo" --json isEmpty --jq .isEmpty)" == true ]] || { echo "Remote already has content. No changes made."; exit 1; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "Commit reviewed edits first."; exit 1; }
export GIT_AUTHOR_NAME=GNNapprentice GIT_COMMITTER_NAME=GNNapprentice GIT_AUTHOR_EMAIL=GNNapprentice@users.noreply.github.com GIT_COMMITTER_EMAIL=GNNapprentice@users.noreply.github.com
snapshot=$(git commit-tree HEAD^{tree} -m 'Publish TrafficHub research console')
git push "https://github.com/$repo.git" "$snapshot:refs/heads/main"
gh repo view "$repo" --web
