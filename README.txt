Deep Learning Project, Phase 2: Emotion, Genre and Time Trends in Urdu Podcasts
Muhammad Burhan Raza (23F-0703) and Haisam Khaleeq (23F-0567)

LINKS
  Live app (Streamlit):  https://urdu-podcast-emotion-app-dhxphw76ykmr9qgelgbndc.streamlit.app/
  App code (GitHub):     https://github.com/Burhan-Raza/urdu-podcast-emotion-app

CONTENTS
  1_Notebook/Phase2_Experiments.ipynb   All experiments, executed on a Colab T4 GPU, with outputs and discussion
  2_Report/Phase2_Report.pdf            4-page IEEE two-column report
  2_Report/Phase2_Plan.pdf              Day-7 half-page plan (hypothesis, advanced component, ablations)
  3_App/                                Streamlit app code and trained weights (same as the GitHub repository)
  4_Contribution/CONTRIBUTION.pdf       Contribution statement (who did what)
  5_Source_Code/                        Stage scripts the notebook is built from, plus the embedding notebook
  6_Results/                            All figures and result tables (CSV) produced by the notebook

TO TEST THE APP
  Open the live app link and upload the CSV of one episode (columns: start_s, transcript).

TO REPRODUCE
  Open 1_Notebook/Phase2_Experiments.ipynb in Colab and choose a T4 GPU. Upload the cleaned CSV folder as
  cleaned_data.zip to /content, then Runtime > Run all (about 30-40 minutes). The dataset is not included,
  as the project brief does not allow it to be redistributed.
