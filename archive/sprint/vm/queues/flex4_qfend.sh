# First flex: the final-config row, the PR test and the static-verify row moved to the second flex (qg1).
# After qfk3 (k=4, 1k output) this flex only signals the end, so the reaper pulls and deletes it.
until grep -q QFK3DONE ~/res/status; do sleep 30; done
echo "QFK4DONE (moved to flex g)" >> ~/res/status; echo QFX1129DONE >> ~/res/status
