# Push the isolated snapshot

Run in this directory, not in the original Holosoma workspace.

Create an empty GitHub repo named omni_auto_balance in your own account and replace YOUR_USERNAME:

~~~bash
git init -b main
git add .
git diff --cached --stat
git commit -m "Package current balance-aware retargeting method"
git remote add origin https://github.com/YOUR_USERNAME/omni_auto_balance.git
git push -u origin main
~~~

Alternatively, after gh auth login, use GitHub CLI:

~~~bash
git init -b main
git add .
git commit -m "Package current balance-aware retargeting method"
gh repo create omni_auto_balance --private --source=. --remote=origin --push
~~~

Choose one path. Invite your professor to a private repository before sharing its link; a public repository does not require an invitation. Curated samples/inputs and samples/results are explicitly whitelisted; newly generated outputs and policies remain ignored. No GitHub credentials are included.

## Update an already initialized repository

For this full implementation expansion:

~~~bash
git add .
git diff --cached --stat
git commit -m "Include complete workspace modules and functionality"
git push -u origin main
~~~

No re-initialization, remote replacement, force push or history rewrite is needed.
