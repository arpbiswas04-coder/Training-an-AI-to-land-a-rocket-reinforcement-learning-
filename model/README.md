# Model artifacts

`runs/` contains locally trained model weights, checkpoints, training configuration, CSV metrics, and evaluation reports. These files stay out of version control by default. Back them up separately if needed.

Existing baseline: `runs/baseline-seed0/model.zip`.

Verified SHA-256 after folder reorganization:

```text
298469733afbb784346d11d376414bed879ad9208833d0808fe66ce20eb694c0
```

The website does not load model weights. `backend/export_dashboard.py` runs this model locally and exports its flights to `frontend/data`.
