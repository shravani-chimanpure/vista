import collections, json, pathlib, random, sys, zipfile

zip_path = sys.argv[1]
out_dir = pathlib.Path(sys.argv[2]); out_dir.mkdir(parents=True, exist_ok=True)
per_class = int(sys.argv[3]) if len(sys.argv) > 3 else 2

z = zipfile.ZipFile(zip_path)
names = z.namelist()
ann = [n for n in names if n.endswith("instances_val2017.json")]
if not ann:
    sys.exit("instances_val2017.json not found in the zip; run:  python -c \"import zipfile,sys;print(zipfile.ZipFile(sys.argv[1]).namelist()[:30])\" <zip>")
coco = json.loads(z.read(ann[0]))
cats = {c["id"]: c["name"] for c in coco["categories"]}
file_of = {i["id"]: i["file_name"] for i in coco["images"]}
per_img = collections.defaultdict(collections.Counter)
for a in coco["annotations"]:
    per_img[a["image_id"]][cats[a["category_id"]]] += 1
in_zip = {pathlib.PurePosixPath(n).name: n for n in names if "val2017" in n and n.lower().endswith((".jpg", ".png"))}

random.seed(1)
lines = []
for cname in sorted(cats.values()):
    # images containing only this class, with few defects, are the clearest tests
    cand = [i for i, c in per_img.items() if set(c) == {cname} and sum(c.values()) <= 3 and file_of[i] in in_zip]
    for i in random.sample(cand, min(per_class, len(cand))):
        fn = file_of[i]
        (out_dir / fn).write_bytes(z.read(in_zip[fn]))
        lines.append(f"{fn}\t{dict(per_img[i])}")
(out_dir / "expected.txt").write_text("\n".join(lines))
print("\n".join(lines))
print(f"\nSaved {len(lines)} images to {out_dir}")