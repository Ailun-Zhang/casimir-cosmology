"""Copy the archived inputs of the lifetime calculation (e4_lifetime.py) from the code release into ../e4_release_data
and verify their SHA-256 against the list below (the hashes of the release's SHA256SUMS.txt): the widths gamma at the
nodes of the expanding torus (higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u*.json,
alpha_s = 0.1180; X_als_u*.json, alpha_s = 0.1189), the summary of that run (C149_run05_summary.json) and the
claim-layer summary C154_summary.json (only relative_form.m0 and critical_mt are read).  These files are identical in
versions 1.0.0 to 1.3.0 of the release, except C154_summary.json, which version 1.1.0 changed in keys that are not
read here; both of its hashes are accepted.  Set DNEC_RELEASE to the release folder first.  The production module
sm_provider.py and its imports are copied by ../c170/setup_from_release.py.
Usage: python -B setup_from_release.py
"""
import hashlib
import os
import shutil
import sys

FILES = [
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u0.0000.json",
  ["012de5f8e99a220c667b5b44dc23a5e3f4b3f1f385a64eafd21979f74dfac73d"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u0.5000.json",
  ["747ee10fd89aa29713f1e3feff836832fc2816b18d84065519907c0e1aa71f50"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u1.0000.json",
  ["aba15157682401e394cae8c1b11590b48f43c95c7530f156bb56f1cd604589ff"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u1.5000.json",
  ["b920a4d3c6981d61c74f68b181ef03dc973c63254b3ca37914949d2d333560d0"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u2.0000.json",
  ["4c37143f8ca9d59c00792c22f70b980595f0dffad3f80ff254d021e95a19e4b1"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u2.5000.json",
  ["97adff0e0b9cb2139dfcc5ac81cf6c52227da69229ff9612a4a905575107f5b4"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u3.0000.json",
  ["c7b62712e632bad728e7e97eb19c747cb2962631e852521b4872408a1378e040"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u3.5000.json",
  ["9294ba40a07094948d46e7a44536aaa30994e8a31076f365d49b05d7ae959f5c"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u4.0000.json",
  ["3d3dd31a940a353035961110bc7e95e05d18c4478b26f964a6b5ab783bfc45b3"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u4.5000.json",
  ["4642e77df2d4822083a17bc22ffc25a2e4bf72daa582eb8ec11f26d40daf4e95"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_main_u5.0000.json",
  ["0674c126f6002d5097b1a47fc5ea0449297b55c7eb8434e4f0f17608c9cb7997"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_als_u0.0000.json",
  ["e000a77c4f9e70e0b3f7f6452d21d0d205eaf39eb4001ba7963dabe0cdbb628e"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_als_u0.5000.json",
  ["aec393fa7a88e8d7ddee8fd2ed579eab6545085b85bfefa5cb9e7409b5f9263b"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_als_u1.0000.json",
  ["9ce1440143dcf1bb382a9cda6ab85e58967c26c87c89941e41bf3266418a5213"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_als_u1.5000.json",
  ["00b3e5860df9273502d4aff1bcad9c287b3d5775e3410800b78aab773c1c1692"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_als_u2.0000.json",
  ["cf3a9248cfbca4607fdd7f0c53abec03cc3a78805a5b2667fe18ce44459ce849"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_als_u2.5000.json",
  ["40800f86f9e7ec17d51b76d89a805fbd995b3d7faebc6be01a5f2a4421bc75e6"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_als_u3.0000.json",
  ["e0412b7596af9d2f5e8a6009d3949a7b234ec9fb47ab11c6961ac1cadd5a584a"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_als_u3.5000.json",
  ["e66fc1cea81e632134a6613e82a32f7dee609c478057b2d516307719087a4ff4"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_als_u4.0000.json",
  ["d1ff68dc282d72515297ed9d26d95f09f52776968344c67b0f83079a7ef55e03"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_als_u4.5000.json",
  ["880c7dcda2222ea8f1c883bd9b2a75a87bf19baf2240245735c1b9f1a6d3f89b"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/shards/X_als_u5.0000.json",
  ["6c9673177ab87436925449b8a49d7e99ef686fda593622e7fe8078692de19ef1"]],
 ["higgs/04_cross_terms/expected/r3/holonomy_cross/run05/C149_run05_summary.json",
  ["f70dec4299f32f0e23bd933c79628c97c67a67a92ab72b4e9858858ea1085d06"]],
 ["higgs/09_claims/expected/w/claims_run05/run01/C154_summary.json",
  ["04a75b7146b4d4fa25b461b04cfdcf992c5ddaebada470e7ef05f3bfea897783", "fbef1794bf86060fbee72ab709fef46a8cb5db93381990a99abc88e033fb78a4"]]
]
HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(os.path.dirname(HERE), "e4_release_data")
REL = os.environ.get("DNEC_RELEASE", "")
if not REL or not os.path.isdir(REL):
    sys.exit("set DNEC_RELEASE to the folder of the code release (Zenodo 10.5281/zenodo.23434067, version 1.0.0 or later)")
bad = 0
for rel, hashes in FILES:
    src = os.path.join(REL, *rel.split("/"))
    dst = os.path.join(DST, *rel.split("/"))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    got = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    ok = got in hashes
    bad += not ok
    print(("ok  " if ok else "BAD ") + rel)
print(f"{len(FILES)} files, {bad} mismatches")
sys.exit(1 if bad else 0)
