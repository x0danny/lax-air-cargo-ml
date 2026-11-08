#!/bin/bash
# T-100 project: put the downloaded BTS files in the right folders, then measure them.
# Safe to run as many times as you want. It only MOVES files named db28*.asc
# from Downloads into ~/t100_project/raw. It never deletes or edits anything,
# and it writes only inside ~/t100_project.

ROOT="$HOME/t100_project/raw"
SRC="${1:-$HOME/Downloads}"
REPORT="$HOME/t100_project/size_report.txt"
mkdir -p "$ROOT/domestic_segment" "$ROOT/domestic_market" "$ROOT/international_segment"

move_files () {   # $1 = file name pattern, $2 = folder
  find "$SRC" -type f -iname "$1" -print0 2>/dev/null | while IFS= read -r -d '' f; do
    base=$(basename "$f" | tr 'A-Z' 'a-z')
    if [ -e "$ROOT/$2/$base" ]; then
      echo "  already have $base (extra copy left where it was)"
    else
      mv "$f" "$ROOT/$2/$base" && echo "  moved $base  ->  $2/"
    fi
  done
}

echo "STEP 1: moving files out of $SRC"
move_files 'db28seg.dd.*.asc' domestic_segment
move_files 'db28mkt.dd.*.asc' domestic_market
move_files 'db28seg.fd.*.asc' international_segment

echo
echo "STEP 2: measuring (this can take a minute or two)"
TMP="$HOME/t100_project/.measure_tmp"   # scratch file, rewritten on every run
: > "$TMP"
{
echo "T-100 size report, $(date)"
echo
printf "%-22s %-36s %8s %12s %8s %8s %5s\n" TABLE FILE MB ROWS FIRST LAST COLS
for t in domestic_segment domestic_market international_segment; do
  for f in "$ROOT/$t"/*.asc; do
    [ -e "$f" ] || continue
    bytes=$(wc -c < "$f" | tr -d ' ')
    awk -F'|' -v t="$t" -v file="$(basename "$f")" -v bytes="$bytes" -v tmp="$TMP" '
      $1 ~ /^[0-9]+$/ { n++; ym = $1 * 100 + $2; c[ym]++; nf[NF - 1]++
                        if (min == "" || ym < min) min = ym; if (ym > max) max = ym }
      END {
        cols = ""; for (k in nf) cols = cols (cols == "" ? "" : ",") k
        printf "%-22s %-36s %8.1f %12d %8s %8s %5s\n", t, file, bytes / 1000000, n, min, max, cols
        for (ym in c) print t "|" ym "|" file "|" c[ym] "|" bytes >> tmp
      }' "$f"
  done
done
echo
awk -F'|' '
  { t = $1; ym = $2; file = $3; n = $4
    raw[t] += n; seen[t] = 1
    if (!((t, file) in fb)) { fb[t, file] = 1; bytes[t] += $5; files[t]++ }
    key = t SUBSEP ym
    if (!(key in best) || file > best[key]) { best[key] = file; keep[key] = n }
    cnt[key]++
    if (first[t] == "" || ym < first[t]) first[t] = ym
    if (ym > last[t]) last[t] = ym }
  END {
    printf "%-22s %5s %9s %13s %13s %8s %8s  %s\n", "TABLE", "FILES", "GB", "RAW ROWS", "CLEAN ROWS", "FIRST", "LAST", "MONTHS MISSING / REPEATED"
    for (t in seen) {
      clean = 0; miss = ""; nmiss = 0; rep = 0
      for (y = int(first[t] / 100); y <= int(last[t] / 100); y++)
        for (m = 1; m <= 12; m++) {
          ym = y * 100 + m; if (ym < first[t] || ym > last[t]) continue
          key = t SUBSEP ym
          if (key in keep) { clean += keep[key]; if (cnt[key] > 1) rep++ }
          else { nmiss++; if (nmiss <= 12) miss = miss " " ym }
        }
      printf "%-22s %5d %9.3f %13d %13d %8s %8s  missing %d%s, repeated %d\n", t, files[t], bytes[t] / 1e9, raw[t], clean, first[t], last[t], nmiss, (nmiss ? " (" miss " )" : ""), rep
      B += bytes[t]; R += raw[t]; C += clean; F += files[t]
    }
    print ""
    printf "TOTAL FILES:        %d of 24\n", F
    printf "TOTAL SIZE:         %.3f GB  (%.3f GiB, %d bytes)\n", B / 1e9, B / 1073741824, B
    printf "TOTAL RAW ROWS:     %d\n", R
    printf "TOTAL CLEAN ROWS:   %d   (each month counted once)\n", C
    printf "CLEARS 2 GB:        %s\n", (B >= 2147483648 ? "YES, by both ways of counting a GB" : (B >= 2000000000 ? "ONLY if a GB is 1,000,000,000 bytes" : "NO, not yet"))
  }' "$TMP"
} | tee "$REPORT"
echo
echo "Saved to $REPORT"
