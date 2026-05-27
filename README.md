
# ExamGuard AI

**ExamGuard AI** is a rubric-based AI exam answer evaluator for subjective answers.

It evaluates student answers using:

1. Semantic similarity
2. Keyword coverage
3. Rubric-based scoring
4. Answer structure analysis
5. Personalized feedback

## Why this project is unique

Most academic AI projects are simple chatbots or quiz generators. ExamGuard AI is different because it provides explainable answer evaluation. It does not only give a mark; it explains why the mark was given.

## Features

- Teacher can add question, model answer, keywords, and rubric
- Student can submit answer
- System generates score
- System identifies missing keywords
- System gives improvement feedback
- Teacher dashboard shows evaluation history
- CSV report download

## Tech Stack

- Python
- Streamlit
- SQLite
- Scikit-learn
- Pandas

## Scoring Formula

Final Score =

- 35% Semantic Similarity
- 25% Keyword Coverage
- 30% Rubric Score
- 10% Structure Quality

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

## Project Structure

```text
examguard_ai_project/
├── app.py
├── requirements.txt
├── README.md
└── sample_dataset.csv
```

## CV Description

**ExamGuard AI — AI-Based Subjective Answer Evaluation System**

Built an NLP-powered exam answer evaluator that assesses student responses using semantic similarity, keyword coverage, rubric-based scoring, and generates personalized feedback with answer-quality insights.

## Future Improvements

- Add login system for student and teacher
- Add PDF answer upload
- Add BanglaBERT or multilingual transformer model
- Add OCR for handwritten answer scripts
- Add plagiarism detection
- Add React + FastAPI version
- Deploy online
