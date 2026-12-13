"""Answering (package D2, 16.11.2026): the questions answered with the model, from the pack of their evidence.

    settings = load_run_settings(config_file)
    outcome = answer_question(question, packed, result, store=store, server=server, budget=budget,
                              settings=settings, prompts=load_prompts())
    code = run_questions(questions, inputs, server, log_path, predictions_path, out)

config      the [answering] settings, and every section of a run with the check that its largest prompt fits
prompts     the prompt files and their SHA256
output      the JSON schema of a reply and its reader
citations   the evidence lines of an answer
postprocess the answer as it goes into the submission
loop        one question: follow-up rounds, repairs, limits
run         many questions: the guard, the run log and its resume, predictions.json
calibration the prompt estimate against the server's counts
remote      the runner of a cloud job

Standard library only.
"""
