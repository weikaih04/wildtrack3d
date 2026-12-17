"""Download HOI4D (https://hoi4d.github.io, CC BY-NC 4.0) from the public OneDrive share links on its website.

OneDrive no longer serves anonymous API requests; we use the anonymous "Badger" token that the OneDrive web
viewer itself uses, then fetch each file's short-lived downloadUrl with resumable curl. Download URLs expire,
so they are re-listed before every attempt. Some OneDrive range responses ignore the Range header and append
the whole file; an over-long file is therefore deleted and restarted.

Parts and sizes (2026-10): rgb 23.3 GB (HOI4D_release.zip), depth 127 GB (HOI4D_depth_video.tar.gz0..6,
cat | tar xz), cad 1.5 GB, annotations 22.3 GB, camera_params, hand_pose 0.4 GB.
usage: python download_hoi4d_onedrive.py --out DIR [part ...]            (default: all parts, sequentially)
       python download_hoi4d_onedrive.py --out DIR --part depth --file HOI4D_depth_video.tar.gz3
Run one process per file for speed (OneDrive throttles per connection to ~7-20 MB/s).
"""
import argparse, base64, json, os, subprocess, time, urllib.request
LINKS = {
    "rgb": "https://1drv.ms/u/c/12e5c3dbeffd0594/EZQF_e_bw-UggBIvAQAAAAAB4AcDOxj_uuh7alRaR9b7MQ?e=GyBNaD",
    "depth": "https://1drv.ms/f/c/12e5c3dbeffd0594/EpQF_e_bw-UggBIpAQAAAAABswaE_tZsrSwsEoBbFh7F2w?e=K797bs",
    "cad": "https://1drv.ms/u/c/12e5c3dbeffd0594/EZQF_e_bw-UggBIsAQAAAAAB5gBbXuK7eDzXQmzDS5W09g?e=DdkFTE",
    "annotations": "https://1drv.ms/u/c/12e5c3dbeffd0594/EZQF_e_bw-UggBIuAQAAAAABELgpzxDxCz58Qov76-wpvw?e=qhyY0h",
    "camera_params": "https://1drv.ms/u/c/12e5c3dbeffd0594/EZQF_e_bw-UggBIqAQAAAAABZBWQ3p5gxd-tu_3rOeSo_A?e=GjWeg8",
    "hand_pose": "https://1drv.ms/u/c/12e5c3dbeffd0594/EZQF_e_bw-UggBIrAQAAAAABHyHqDhs5CpJAkWTAQoGWxQ?e=ALFMCD",
}

def token():
    req = urllib.request.Request("https://api-badgerp.svc.ms/v1.0/token",
        data=json.dumps({"appId": "5cbed6ac-a083-4e14-b191-b4ba07653de2"}).encode(),
        headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))["token"]

def api(path):
    r = urllib.request.Request("https://my.microsoftpersonalcontent.com/_api/v2.0/" + path,
        headers={"Authorization": "Badger " + token(), "Prefer": "autoredeem"})
    return json.load(urllib.request.urlopen(r))

def items(link):
    """[(name, size, downloadUrl)]; download URLs are short-lived, so re-list before each attempt."""
    s = "u!" + base64.urlsafe_b64encode(link.encode()).decode().rstrip("=")
    d = api(f"shares/{s}/driveitem")
    if "folder" in d:
        d = api(f"shares/{s}/driveitem?$expand=children")
        return [(c["name"], c["size"], c["@content.downloadUrl"]) for c in d["children"]]
    return [(d["name"], d["size"], d["@content.downloadUrl"])]

def fetch(link, name, size, dst):
    for attempt in range(20):
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            return True
        if os.path.exists(dst) and os.path.getsize(dst) > size:  # server ignored the range request and appended
            os.remove(dst)
        url = {n: u for n, _, u in items(link)}[name]
        subprocess.run(["curl", "-sSfL", "-C", "-", "-o", dst, url])
        time.sleep(3)
    return os.path.exists(dst) and os.path.getsize(dst) == size

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--part", nargs="*", default=list(LINKS))
    ap.add_argument("--file", help="only this file of a folder part (e.g. one depth chunk)")
    a = ap.parse_args()
    for k in a.part:
        os.makedirs(f"{a.out}/{k}", exist_ok=True)
        for name, size, _ in items(LINKS[k]):
            if a.file and name != a.file:
                continue
            ok = fetch(LINKS[k], name, size, f"{a.out}/{k}/{name}")
            print(k, name, size, "OK" if ok else "FAIL", flush=True)


if __name__ == "__main__":
    main()
