# Advisor Feedback

Project: Agent-to-Agent Authentication via Private Provenance Watermarking  
Team: Daniel Vennemeyer, Vishesh Anand, Aniruddhan Ramesh  
Advisor: Dr. Tianyu Jiang

## 1. Meeting record

| Item | Record |
|---|---|
| Date | Nov 18, 2026 |
| Duration | No meeting, the review was by email |
| Attendees | Dr. Tianyu Jiang, Vishesh Anand |
| Format | Email |
| Deck version reviewed | Draft 1, commit a06c20c, Presentation/Fall_Design_Presentation_Draft.pptx |

## 2. Feedback log

| # | Slides | What Dr. Jiang said | Response | Change made | Owner | Status |
|---|---|---|---|---|---|---|
| F1 | All | "Presentation looks fine. Lets talk about the watermarking implementation again later." | Accepted | No slide change was needed for this. We will go over the watermarking implementation with him with the Dec 2 comparison, and we logged our own changes from draft 1 to the final deck in F2 to F5. | Aniruddhan | Open |
| F2 | 5 | No comment, our own change | Made by us | We removed the Context Gate box from the D0 diagram, so text from the shared channels now goes straight to the Verifier. The Verifier and the Trust Policy Engine already label the text, so the gate overlapped with them. | Aniruddhan | Done |
| F3 | 1 to 11, 18 | No comment, our own change | Made by us | We changed the speaking order to Daniel on slides 1 to 4, Aniruddhan on 5 to 7 and Vishesh on 8 to 11, and the outline slide now has the seconds per slide from the recording. | Aniruddhan | Done |
| F4 | 19 | No comment, our own change | Made by us | We recorded with OBS instead of Zoom, the video link is on SharePoint instead of YouTube, and the length is 10 minutes 24 seconds. | Aniruddhan | Done |
| F5 | All | No comment, our own change | Made by us | We changed the footer from "draft 1" to "Team AI Safety, Fall Design Presentation" and named the file Team_AI_Safety_Presentation_Final. | Aniruddhan | Done |

## 3. Summary of changes

Dr. Jiang reviewed draft 1 by email and said the presentation looks fine, and that we should talk about the watermarking implementation again later, so he did not ask for any slide changes. We still made a few changes of our own between the draft and the final, and we logged each one. The main design change is on slide 5, where we took the Context Gate out of the D0 diagram because the Verifier and the Trust Policy Engine already label the text. We also changed the speaking order so each of us presents one block of slides, and we updated the outline slide with the times from our recording. The recording plan slide now says we used OBS and a SharePoint link, and the video runs 10 minutes 24 seconds. The final deck is Presentation/Team_AI_Safety_Presentation_Final.pptx on the docs/assignment13 branch, commit 0077272.

## 4. Open items

| Item | Owner | Expected close |
|---|---|---|
| Watermark compared with signing and logging (slide 9), and the watermarking implementation gone over with Dr. Jiang | Aniruddhan | Dec 2, 2026 |
