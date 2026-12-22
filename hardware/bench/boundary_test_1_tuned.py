"""Repeat the data-tuned Boundry Test 1; defaults to the validated fast preset."""
import argparse
import json
from pathlib import Path
from boundary_test_1 import run

def preset_settings(name=None):
    config=json.loads(Path(__file__).with_name('controller_tuning.json').read_text())
    current=json.loads(Path(__file__).with_name('servo_roles.json').read_text())
    if config['axis_ids']!=[current['pan_id'],current['tilt_id']] or config['home_targets']!=[current['pan_home_position'],current['tilt_home_position']]:
        raise ValueError('Tuning setup changed; revalidate before running the preset')
    name=name or config['default_preset']
    if name not in config['presets']: raise ValueError('Unknown tuned preset')
    return dict(config['controller'],**config['presets'][name],label='tuned_'+name)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset',choices=['precision','fast','fastest_checked','figure8_checked'])
    run(**preset_settings(parser.parse_args().preset))
