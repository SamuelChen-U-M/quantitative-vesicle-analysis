"""Create a validated calibration from matched multicolour bead landmarks.

python calibrate_channels.py --landmarks landmarks.json --out calibration.json
Input coordinates are [row, column] in native pixels, never x/y. Calibration
beads should span the field and use the same objective/zoom/pixel size as data.
"""
import argparse,json
from pathlib import Path
from vesicle_alignment import fit_calibration


def build_calibration(data):
    shape=data['image_shape'];pixel=float(data['micron_per_pixel'])
    if len(shape)!=2 or min(shape)<1 or pixel<=0:raise ValueError('Invalid shape or pixel calibration.')
    result=dict(schema_version=1,direction='structural_to_signal_rc',image_shape=shape,
                micron_per_pixel=pixel,acquisition_notes=data.get('acquisition_notes',''),channels={})
    for channel,record in data['channels'].items():
        fitted=fit_calibration(record['structural_rc'],record['signal_rc'],record.get('kind','translation'))
        if fitted['validation_rms_px']>1:raise ValueError(f'{channel}: held-out landmark error exceeds 1 px; inspect matches/calibration model.')
        result['channels'][channel]=fitted
    if not result['channels']:raise ValueError('No calibration channels.')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--landmarks',required=True);p.add_argument('--out',required=True)
    args=p.parse_args();result=build_calibration(json.loads(Path(args.landmarks).read_text(encoding='utf-8')))
    Path(args.out).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f"Wrote {args.out}")


if __name__=='__main__':main()
