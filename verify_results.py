import json
from pathlib import Path

root=Path(__file__).resolve().parent
t=json.loads((root/'cohort_ct_poc_results.json').read_text())
i=json.loads((root/'cohort_ct_imaging_poc_results.json').read_text())
d=json.loads((root/'real_dicom_pilot_results.json').read_text())
assert t['ks_pass_rate_le_0_10'] >= .8
assert t['categorical_pass_rate_le_0_05'] >= .8
assert t['imbalance_reduction_pct'] >= 50
assert i['held_out_imaging_completion_rate'] >= .95
assert i['kvp_wasserstein_variability_reduction_pct'] >= 30
assert min(i['radiomic_proxy_ccc_by_noise_hu'].values()) >= .85
assert d['frames'] == 2 and d['rows'] == 512 and d['columns'] == 512
assert min(d['mean_feature_ccc_by_noise_hu'].values()) >= .85
print('COHORT-CT technical evidence checks: PASS')
