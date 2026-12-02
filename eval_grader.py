import json
from sklearn.metrics import mean_absolute_error, cohen_kappa_score
from pipeline import QAPipeline

# Format: (reference_answer, learner_response, human_rubric_score_0_to_5)
TEST_CASES = [
    ("Eloquent ORM", "Eloquent ORM", 5),
    ("HTTP POST requests", "POST requests sent over HTTP", 5),
    ("database migration", "running a database migration", 5),
    ("CSRF token protection", "protecting forms with a CSRF token", 5),
    ("middleware authentication", "checking user login via middleware", 4),
    ("relational database schema", "the structure of tables in a relational database", 4),
    ("blade template engine", "Laravel's templating engine for views", 4),
    ("dependency injection", "passing dependencies into a class constructor", 3),
    ("RESTful API routing", "defining routes for an API", 3),
    ("session storage", "storing temporary data", 2),
    ("query builder", "writing SQL", 2),
    ("composer package manager", "a JavaScript library", 1),
    ("artisan command line", "a frontend CSS framework", 0),
    ("MVC architecture", "completely unrelated answer", 0),
    ("service container", "", 0),
]


def main():
    pipe = QAPipeline("Turu67/flan-t5-base-pdf-qa")
    human_scores = []
    model_scores = []
    details = []

    for ref, student, human in TEST_CASES:
        res = pipe.grade_short_answer(student, ref)
        pred = res["score"]
        human_scores.append(human)
        model_scores.append(pred)
        details.append({
            "reference": ref,
            "learner_answer": student,
            "human_score": human,
            "predicted_score": pred,
            "similarity": res["similarity"],
            "concept_overlap": res["concept_overlap"],
        })

    mae = round(float(mean_absolute_error(human_scores, model_scores)), 4)
    qwk = round(float(cohen_kappa_score(human_scores, model_scores, weights="quadratic")), 4)

    output = {
        "num_samples": len(TEST_CASES),
        "MAE": mae,
        "QWK": qwk,
        "samples": details,
    }

    with open("grader_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"MAE: {mae} (Target <= 0.75)")
    print(f"QWK: {qwk} (Target >= 0.70)")


if __name__ == "__main__":
    main()