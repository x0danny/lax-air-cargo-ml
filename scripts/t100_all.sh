#!/bin/bash
# T-100 project, all in one: download the 24 BTS zips, unzip them, sort them
# into folders, and measure the total size and row count.
# Writes only inside ~/t100_project. Never deletes anything.
# Run it again any time: files already downloaded are skipped.

P="$HOME/t100_project"
Z="$P/zips"
U="$P/unzipped"
mkdir -p "$Z" "$U"

echo "Free disk space (need about 6 GB):"
df -h "$HOME" | tail -1
echo

URLS=(
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-segments/db28seg.dd.wac.1990.2000.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-segments/db28seg.dd.wac.2001.2010.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-segments/db28seg.dd.wac.2011.2020.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-segments/db28seg.dd.wac.2021.2022.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-segments/DB28SEG.DD.WAC.202301.202312.REL01.04MAR2024.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-segments/DB28SEG.DD.WAC.202401.202412.REL01.04MAR2025.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-segments/DB28SEG.DD.WAC.202501.202512.REL01.03MAR2026.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-segments/DB28SEG.DD.WAC.202507.202606.REL01.03SEP2026.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-markets/db28mkt.dd.wac.1990.2000.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-markets/db28mkt.dd.wac.2001.2010.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-markets/db28mkt.dd.wac.2011.2020.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-markets/db28mkt.dd.wac.2021.2022.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-markets/DB28MKT.DD.WAC.202301.202312.REL01.04MAR2024.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-markets/DB28MKT.DD.WAC.202401.202412.REL01.04MAR2025.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-markets/DB28MKT.DD.WAC.202501.202512.REL01.03MAR2026.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/domestic-markets/DB28MKT.DD.WAC.202507.202606.REL01.03SEP2026.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/international-segments/db28seg.fd.wac.1990.2000.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/international-segments/db28seg.fd.wac.2001.2010.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/international-segments/db28seg.fd.wac.2011.2020.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/international-segments/db28seg.fd.wac.2021.2022.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/international-segments/DB28SEG.FD.WAC.202301.202312.REL01.04MAR2024.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/international-segments/DB28SEG.FD.WAC.202401.202412.REL01.04MAR2025.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/international-segments/DB28SEG.FD.WAC.202501.202512.REL01.03MAR2026.zip
https://www.bts.gov/sites/bts.dot.gov/files/docs/airline-data/international-segments/DB28SEG.FD.WAC.202507.202606.REL01.03SEP2026.zip
)

echo "STEP A: downloading ${#URLS[@]} files"
FAILED=""
i=0
for url in "${URLS[@]}"; do
  i=$((i + 1))
  name=$(basename "$url")
  f="$Z/$name"
  if [ -s "$f" ] && unzip -tq "$f" >/dev/null 2>&1; then
    echo "  [$i/${#URLS[@]}] already have $name"
    continue
  fi
  ok=0
  for try in 1 2 3; do
    echo "  [$i/${#URLS[@]}] downloading $name (try $try)"
    if curl -L --fail -sS -A "Mozilla/5.0" -o "$f" "$url" && unzip -tq "$f" >/dev/null 2>&1; then
      ok=1; break
    fi
    sleep 3
  done
  [ "$ok" = 1 ] || FAILED="$FAILED
  $url"
done

echo
echo "STEP B: unzipping"
for f in "$Z"/*.zip; do
  [ -e "$f" ] || continue
  unzip -tq "$f" >/dev/null 2>&1 || { echo "  skipping broken zip $(basename "$f")"; continue; }
  d="$U/$(basename "$f" .zip)"
  if [ -e "$d/.unzipped" ]; then echo "  already unzipped $(basename "$f")"; continue; fi
  mkdir -p "$d"
  unzip -n -q "$f" -d "$d" && : > "$d/.unzipped" && echo "  unzipped $(basename "$f")"
done

if [ -n "$FAILED" ]; then
  echo
  echo "THESE DOWNLOADS FAILED (click them in your browser, then run this script again):$FAILED"
fi
echo

# ---------- sort into folders and measure ----------
ROOT="$HOME/t100_project/raw"
SRC="$U"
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
