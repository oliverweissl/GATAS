# Human study

`docs/` holds the survey site as shown to the participants (served by GitHub Pages, `index.html` in the root redirects to it). Every participant
rated 32 recordings: 2 for each of 16 configurations (2 tasks x 2 ASR models x GATAS / SMACK / ALIF / original audio). The paper reports the ASR task.

- `responses.csv`: one row per rating (anonymous participant id). `understood_match`: does what you heard correspond to the shown original text?
  `plausible_transcription`: does it correspond to the shown transcription of the ASR model?
- `recordings.csv`: condition, attacked model, sentence, UTMOS and m-validity of every recording (`docs/audio/<item>.wav`).

Analysis: `analysis/RQ3_Validity.ipynb`, which needs neither a GPU nor any other results.
