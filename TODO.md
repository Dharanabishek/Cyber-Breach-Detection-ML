# TODO - Fix CSV upload + safe/phishing output

- [ ] Fix `allowed_file(filename)` in `app.py` to only validate CSV extension.
- [ ] Improve label preprocessing in `train()` to be case-insensitive and handle common label variants (good/safe/benign/0 vs bad/phishing/malicious/1).
- [ ] Improve CSV validation errors in `/upload` (show clearer messages; handle empty file / bad parse).
- [ ] Make `/predict` confidence calculation safer (handle models without `predict_proba`).
- [x] Run app and manually test: upload CSV -> train -> predict -> verify result.


