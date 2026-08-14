# COHORT-CT Proof of Concept

Reproducible technical evidence for the AI-BOOST Challenge 3 concept note:
synthetic cohort enhancement, missing-variable completion, mathematical 3D-CT
phantoms, acquisition completion, kVp harmonisation, robustness and real-DICOM
ingestion.

## Evidence levels

| Component | Input | What it proves | What it does **not** prove |
|---|---|---|---|
| `cohort_ct_poc.py` | Fully simulated tabular cohort | Executable mixed-type generation, completion and KPI pipeline | Clinical validity |
| `cohort_ct_imaging_poc.py` | Mathematical 3D phantoms | Executable imaging-completion, harmonisation and CCC interfaces | Real-image or diagnostic performance |
| `real_dicom_pilot.py` | Public MIT-licensed Enhanced CT test object | Real DICOM ingestion, HU conversion, provenance and perturbation testing | Thoracic-cancer validation |

No patient, hospital, EUCAIM or AI-BOOST challenge data are included.

## Reproduce

```bash
python -m pip install -r requirements.txt
python cohort_ct_poc.py
python cohort_ct_imaging_poc.py
python real_dicom_pilot.py
python verify_results.py
```

`real_dicom_pilot.py` downloads the public test object directly from
`pydicom/pydicom-data`; the DICOM file is excluded from version control.

## Outputs

- `cohort_ct_poc_results.json`
- `cohort_ct_imaging_poc_results.json`
- `real_dicom_pilot_results.json`

All scripts use seed `20260814`. Results are technical feasibility evidence and
must not be presented as medical-device, clinical or challenge-dataset results.

## Intended next step

Replace the lightweight baselines with conditional tabular and 3D latent
diffusion models inside the authorised EUCAIM-compatible Secure Processing
Environment, then validate using the official Challenge 3 KPI settings.

## Applicant

Dr Murat Binay — individual applicant and project lead.

Clinical review: Dr Songül Binay, Pulmonology and Intensive Care Medicine.
Named thoracic-radiology/medical-imaging adviser: to be added only after written
agreement.

