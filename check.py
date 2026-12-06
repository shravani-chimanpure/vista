import collections, json, pathlib, random, sys, zipfile

zip_path = sys.argv[1]
out_dir = pathlib.Path(sys.argv[2]); out_dir.mkdir(parents=True, exist_ok=True)
per_class = int(sys.argv[3]) if len(sys.argv) > 3 else 2
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 7

z = zipfile.ZipFile(zip_path)
names = z.namelist()
ann = [n for n in names if n.endswith("instances_val2017.json")]
if not ann:
    sys.exit("instances_val2017.json not found in the zip")
coco = json.loads(z.read(ann[0]))
cats = {c["id"]: c["name"] for c in coco["categories"]}
file_of = {i["id"]: i["file_name"] for i in coco["images"]}
per_img = collections.defaultdict(collections.Counter)
for a in coco["annotations"]:
    per_img[a["image_id"]][cats[a["category_id"]]] += 1
in_zip = {pathlib.PurePosixPath(n).name: n for n in names if "val2017" in n and n.lower().endswith((".jpg", ".png"))}

exp_file = out_dir / "expected.txt"
have = {l.split("\t")[0] for l in exp_file.read_text().splitlines()} if exp_file.exists() else set()
random.seed(seed)
lines = []
for cname in sorted(cats.values()):
    cand = [i for i, c in per_img.items()
            if set(c) == {cname} and sum(c.values()) <= 3
            and file_of[i] in in_zip and file_of[i] not in have]
    for i in random.sample(cand, min(per_class, len(cand))):
        fn = file_of[i]
        (out_dir / fn).write_bytes(z.read(in_zip[fn]))
        lines.append(f"{fn}\t{dict(per_img[i])}")
with exp_file.open("a") as f:
    for l in lines:
        f.write(("\n" if exp_file.stat().st_size else "") + l)
print("\n".join(lines))
print(f"\nAdded {len(lines)} new images to {out_dir}")