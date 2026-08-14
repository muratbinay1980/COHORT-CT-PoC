"""COHORT-CT open real-DICOM ingestion pilot.

Input: pydicom/pydicom-data ``eCT_Supplemental.dcm`` (MIT-licensed repository).
The image is a public CT test sample, not a thoracic cancer cohort. The pilot
demonstrates byte-level DICOM ingestion and deterministic robustness metrics.
No data file is redistributed by this project.
"""
from __future__ import annotations

import hashlib, json, struct, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
PATH = ROOT / "real_ect_ct.dcm"
SOURCE = "https://raw.githubusercontent.com/pydicom/pydicom-data/master/data_store/data/eCT_Supplemental.dcm"
LONG_VR = {b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"UC", b"UR", b"UT", b"UN"}


def parse_explicit_le(data: bytes, pos=132, stop_after_meta=False):
    tags = {}
    while pos + 8 <= len(data):
        start = pos
        group, elem = struct.unpack_from("<HH", data, pos); pos += 4
        if stop_after_meta and group != 0x0002: return tags, start
        vr = data[pos:pos+2]; pos += 2
        if vr in LONG_VR:
            pos += 2; length = struct.unpack_from("<I", data, pos)[0]; pos += 4
        else:
            length = struct.unpack_from("<H", data, pos)[0]; pos += 2
        if length == 0xFFFFFFFF: break
        value = data[pos:pos+length]; pos += length
        tags[(group, elem)] = (vr, value)
        if (group, elem) == (0x7FE0, 0x0010): break
    return tags, pos


def parse_implicit_le(data: bytes, pos: int):
    tags = {}
    while pos + 8 <= len(data):
        group, elem, length = struct.unpack_from("<HHI", data, pos); pos += 8
        if length == 0xFFFFFFFF: break
        value = data[pos:pos+length]; pos += length
        tags[(group,elem)] = (b"UN",value)
        if (group,elem)==(0x7FE0,0x0010): break
    return tags


def find_explicit_tag(data: bytes, tag):
    marker=struct.pack("<HH",*tag); pos=data.find(marker)
    if pos<0: raise KeyError(tag)
    vr=data[pos+4:pos+6]
    if vr in LONG_VR: length=struct.unpack_from("<I",data,pos+8)[0]; start=pos+12
    else: length=struct.unpack_from("<H",data,pos+6)[0]; start=pos+8
    return vr,data[start:start+length]


def num(tags, tag, fmt, default):
    if tag not in tags: return default
    value = tags[tag][1]
    try:
        if tags[tag][0] in {b"US", b"SS"} or (tags[tag][0]==b"UN" and fmt in {"H","h"} and len(value)==2):
            return struct.unpack("<" + fmt, value[:struct.calcsize(fmt)])[0]
        return float(value.decode("ascii").strip(" \0"))
    except Exception: return default


def ccc(x, y):
    return float(2*np.cov(x,y,ddof=0)[0,1]/(np.var(x)+np.var(y)+(np.mean(x)-np.mean(y))**2+1e-12))


def features(img):
    lo, hi = np.percentile(img, [5,95]); roi = img[(img>=lo)&(img<=hi)]
    return np.array([roi.mean(), roi.std(), np.median(roi), np.percentile(roi,25), np.percentile(roi,75)])


def main():
    if not PATH.exists():
        urllib.request.urlretrieve(SOURCE, PATH)
    raw = PATH.read_bytes(); meta, start = parse_explicit_le(raw, stop_after_meta=True)
    ts = meta.get((0x0002,0x0010),(b"UI",b""))[1].decode("ascii","ignore").strip(" \0")
    tags = parse_implicit_le(raw,start) if ts=="1.2.840.10008.1.2" else parse_explicit_le(raw,start)[0]
    for tag in [(0x0028,0x0008),(0x0028,0x0010),(0x0028,0x0011),(0x0028,0x0100),(0x0028,0x0103),
                (0x0028,0x1052),(0x0028,0x1053),(0x7FE0,0x0010)]:
        if tag not in tags:
            try: tags[tag]=find_explicit_tag(raw,tag)
            except KeyError: pass
    rows = int(num(tags,(0x0028,0x0010),"H",0)); cols = int(num(tags,(0x0028,0x0011),"H",0))
    frames = int(num(tags,(0x0028,0x0008),"H",1))
    bits = int(num(tags,(0x0028,0x0100),"H",16)); signed = int(num(tags,(0x0028,0x0103),"H",0))
    slope = float(num(tags,(0x0028,0x1053),"H",1)); intercept = float(num(tags,(0x0028,0x1052),"H",0))
    pixel = tags[(0x7FE0,0x0010)][1]
    dtype = np.int16 if signed else np.uint16
    img = np.frombuffer(pixel, dtype=dtype, count=frames*rows*cols).reshape(frames,rows,cols).astype(float)
    hu = img*slope+intercept
    rng=np.random.default_rng(20260814); base=features(hu)
    cccs={}
    for sigma in (5,10,20):
        vals=[]
        for _ in range(30): vals.append(features(hu+rng.normal(0,sigma,hu.shape)))
        vals=np.array(vals)
        # CCC across the five deterministic summary-feature dimensions,
        # averaged over perturbation repetitions.
        cccs[str(sigma)]=float(np.mean([ccc(base,v) for v in vals]))
    result={
      "scope":"public real CT DICOM ingestion test; not thoracic-cancer validation",
      "source_repository":"pydicom/pydicom-data", "source_file":"data_store/data/eCT_Supplemental.dcm",
      "source_url":SOURCE, "repository_license":"MIT", "redistributed":False,
      "sha256":hashlib.sha256(raw).hexdigest(), "frames":frames, "rows":rows, "columns":cols,
      "bits_allocated":bits, "pixel_representation":signed, "rescale_slope":slope,
      "rescale_intercept":intercept, "hu_min":float(hu.min()), "hu_max":float(hu.max()),
      "mean_feature_ccc_by_noise_hu":cccs,
    }
    (ROOT/"real_dicom_pilot_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
