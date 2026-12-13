# Correct a graded homework notebook

Use `dirty/hw_corrections.ipynb` as the template for the HTML tables and correction markers.
Edit the target notebook using the grader feedback in the screenshot I provide.
If the target notebook, the screenshot, or part of the feedback is missing or unclear, ask rather than guessing.

## 1. Fill in the feedback tables

- Match each grader comment to the actual task or subtask in the notebook.
  Use the notebook's task identifiers, not the example's placeholder numbers.
- Put feedback you are addressing under **Исправления** by default.
  If you think a comment warrants an appeal, explain why and ask me before adding it under **Апелляция**.
- Follow the template's HTML and keep each task's correction table and appeal table in separate Markdown cells.
  Use one row per relevant grader comment, with no placeholder rows.
  Copy the grader's wording, and make sure each correction's row number matches its markers in the solution.
- For the student comment on a correction, use `Исправил.` by default.
  If it does not fit, use a similarly short comment in Russian.
  For an approved appeal, give a brief reason in Russian instead.

## 2. Apply and mark the corrections

Make the changes needed to address the feedback and leave unrelated content alone.
Use the template's HTML for `Начало исправления N` and `Конец исправления N`, replacing `N` with the matching row number.
Put each marker in its own Markdown cell, separate from the correction.
If several corrections apply to the same cell, keep their table rows separate but use one pair of markers.
List all matching row numbers in both markers, for example `Начало исправления K,L,M` and `Конец исправления K,L,M`.

- **Short correction:** Place the begin marker immediately before the corrected cell or cells and the end marker
  immediately after them.
- **Large corrected cell:** Put both markers before the large cell.
  Between the markers, add a separate Markdown cell or comment-only code cell.
  Start the note with `Исправлено в ячейке ниже:` and briefly show only the relevant code or Markdown diff.
  The order is: begin marker → short diff cell → end marker → large corrected cell.
