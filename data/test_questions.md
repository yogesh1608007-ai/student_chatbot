# Manual Test Questions (Phase 10)

These are NEW phrasings, different from the training examples in
`intents.json`, used to manually sanity-check the chatbot. Run each
through the Streamlit app (or `python3 -m utils.chatbot` after editing
the `__main__` block) and note what actually happens.

| # | Question | Expected Intent | Expected Behavior |
|---|----------|------------------|--------------------|
| 1 | Hey, good to see you | greeting | Friendly greeting response |
| 2 | I have to go now, thanks | farewell | Farewell response |
| 3 | What documents do I need to submit for admission? | admission_query | Admission info |
| 4 | Can I still apply after the deadline? | admission_query | Admission info |
| 5 | How much do I owe the college this semester? | fee_query | Fee info |
| 6 | Can I pay hostel fee separately from tuition? | fee_query | Fee info |
| 7 | Which branches are available for engineering? | courses_query | Course info |
| 8 | Can I do a certification alongside my degree? | courses_query | Course info |
| 9 | What time is my first class tomorrow? | timetable_query | Timetable info |
| 10 | Has my lab session been rescheduled? | timetable_query | Timetable info |
| 11 | How many days until the final exam? | exam_query | Exam info |
| 12 | Where do I collect my admit card from? | exam_query | Exam info |
| 13 | I want to check my marks online | result_query | Result info |
| 14 | Can I request a re-check of my paper? | result_query | Result info |
| 15 | Are there any scholarships for sports students? | scholarship_query | Scholarship info |
| 16 | What is the income limit for a need-based scholarship? | scholarship_query | Scholarship info |
| 17 | I missed a few classes, will I be barred from exams? | attendance_query | Attendance info |
| 18 | How do I apply for medical leave attendance exemption? | attendance_query | Attendance info |
| 19 | Can I keep a library book for two weeks? | library_query | Library info |
| 20 | Is the library open during summer break? | library_query | Library info |
| 21 | Do first-years get hostel rooms automatically? | hostel_query | Hostel info |
| 22 | What is the process to change my hostel roommate? | hostel_query | Hostel info |
| 23 | Which companies hired the most students last year? | placement_query | Placement info |
| 24 | Do you help with interview preparation? | placement_query | Placement info |
| 25 | Is there a swimming pool on campus? | facilities_query | Facilities info |
| 26 | Where can I charge my laptop between classes? | facilities_query | Facilities info |
| 27 | When does the next semester officially begin? | academic_calendar_query | Academic calendar info |
| 28 | Is there a break before the final exams? | academic_calendar_query | Academic calendar info |
| 29 | How do I contact the college if I have an urgent issue? | general_faq | General FAQ info |
| 30 | Who should I talk to about a faculty complaint? | general_faq | General FAQ info |
| 31 | asvhjkasvhjkas random text 12345 | fallback | Fallback message shown |
| 32 | What's the weather like today? | fallback (or misclassified) | Likely fallback — out of scope for this chatbot |
| 33 | Tell me a joke | fallback | Fallback message shown |
| 34 | Can you help me with my math homework? | fallback | Fallback message shown |
| 35 | What is the capital of France? | fallback | Fallback message shown |

## What to record for your report

For each row, note: the intent your chatbot actually predicted, the
confidence score shown in the UI, and whether the response was
appropriate. Rows 31–35 specifically test the fallback mechanism for
out-of-scope or nonsensical input — the chatbot should NOT confidently
answer these.
