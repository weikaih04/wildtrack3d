"""Index every member of the TACO HF zips (central directories read over HTTP range requests) so the exporter
can fetch single sequences without downloading the 17-91 GB archives.
    python index_taco.py OUT.pkl
"""
import json, pickle, sys, urllib.request
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import httpzip
B = 'https://huggingface.co/datasets/leolyliu/TACO/resolve/main/'
API = 'https://huggingface.co/api/datasets/leolyliu/TACO/tree/main'
zips = [x['path'] for x in json.load(urllib.request.urlopen(API)) if x['path'].endswith('.zip')]
for sub in ('Allocentric_RGB_Videos', 'Marker_Removed_Allocentric_RGB_Videos'):
    zips += [x['path'] for x in json.load(urllib.request.urlopen(f'{API}/{sub}'))]
index = {}
for z in zips:
    zf = httpzip.open_zip(B + z)
    index[z] = [dict(name=i.filename, header_offset=i.header_offset, compress_size=i.compress_size,
                     file_size=i.file_size, CRC=i.CRC, compress_type=i.compress_type) for i in zf.infolist() if not i.is_dir()]
    print(z, len(index[z]), flush=True)
pickle.dump(index, open(sys.argv[1], 'wb'))
