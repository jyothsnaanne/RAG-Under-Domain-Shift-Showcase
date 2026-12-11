# Demo video script (about 6 minutes)

Author: Jyothsna Anne · Project: RAG Under Domain Shift

A screen recording with your voice. Do not read it word for word: the "Say" column is what to get across, in your own words. The video should show the web pages and the slides, not code, terminals with IDs, or the AWS console.

## Before you record

1. Start both demos (two terminal tabs, then close or hide the terminals):
   - `scripts/showcase_demo.py`, then open http://127.0.0.1:8770
   - `scripts/demo_ui.py`, then open http://127.0.0.1:8765 (needs the AWS stack running)
2. **Warm up the agent**: on the 8765 page ask any question once. The first agent call takes about 13 seconds; later ones about 4.
3. Browser zoom 110% to 125%, bookmarks bar hidden, other tabs closed, notifications off, resolution 1920x1080.
4. Run every question below once before recording, and note any answer that differs from this script (the generative system can vary slightly between runs). Say what you actually see.
5. Have the deck open on the results slide. Do not show your email, the AWS account ID, the AWS console or any terminal output that contains them.

## Timed script

| Time | On screen | Say |
|---|---|---|
| 0:00 to 0:30 | Title slide | I am Jyothsna Anne. This project asks how much a question-answering system loses when the documents change from Wikipedia to COVID-19 research papers, and how much training on the new documents wins back. |
| 0:30 to 1:15 | Architecture slide | Two systems get the same top 5 passages from a search. The non-generative one is a small model I fine-tuned that picks the answer words out of a passage. The generative one is Amazon Nova Lite, which writes the answer from the passages and three examples. I scored both with BERTScore on the same questions in both domains. |
| 1:15 to 2:45 | Showcase page (8770). Domain A tab, click **What is the UN's climate change treaty?** | Both systems get it right. The passage on the left has the answer highlighted: blue is what the reader picked, orange is what Nova Lite wrote. |
| | Still domain A, click **What did Biraben say about the plague in Europe?** (the "only generative right" group) | Here only the generative system gets it. Look at the reference answer and the two BERTScores in the bar at the top. |
| | Domain B tab, click **At what temperatures was the assay completed?** | In the COVID-19 papers the reader picks a span about Iceland, while Nova Lite finds "32uC, 37uC, 42uC" in the right passage. Both had the right passage from the search. |
| | Click **What is the estimate of the basic reproduction number?** (the "both wrong" group), then type **Which receptor does SARS-CoV-2 use to enter human cells?** | The metric marks both systems wrong here. The reader picks an unrelated span; Nova Lite says "around 2.2" for a reference of "2.2", which is close but just under my BERTScore cutoff of 60, so it also shows that the cutoff is strict about wording. When I type my own question, Nova Lite says "human ACE2" and the reader returns an unrelated span, because it can only copy, not write. |
| 2:45 to 3:45 | Results slide (table, then the four-group chart) | Moving to COVID-19 papers, the reader loses 39.3 BERTScore points, from 75.2 to 35.9. The generator loses 29.9, from 86.0 to 56.1. The gap between those drops is significant. In 223 of 539 COVID questions both are wrong, against 43 of 500 in Wikipedia. |
| 3:45 to 4:45 | AWS page (8765). Click the first sample, **How many nucleotides does bovine coronavirus contain?** | This one runs on AWS: API Gateway, Lambda and a Bedrock Knowledge Base on the left, and an agent on AgentCore on the right. Plain RAG says "31 kb", which the paper also says. The agent searches, then checks that its answer is in the passage, and gives "30,847 nucleotides" with a grounded badge. |
| | Click **What is the capital of the moon?** | An unanswerable question. The agent should say it does not know instead of making something up. (Check what plain RAG says before recording and describe what you see.) |
| 4:45 to 5:30 | Slide: what went wrong | Three things I found by testing. One question made the agent search 86 times, so I capped it at 8 tool calls. BERTScore can give a wrong number a high score: it scored 2015 against 2009 at 86, so my error analysis looks for those. And the agent did not beat plain RAG, partly because of that cap. |
| 5:30 to 6:00 | Closing slide | Retrieval mattered as much as the model: in COVID-19, 69 of 262 wrong generative answers came from search missing the passage and 193 from misreading it. Next I would test longer answers and a higher call limit for the agent. The write-up and slides are in my public repo. Thank you. |

## If something goes wrong on camera

- **The AWS page is slow or errors:** say the agent's first call is slow, wait, or switch to the local showcase page. Do not cut the error out if it explains something true about the system.
- **An answer differs from this script:** describe the answer you see. The point of each step (the reader copies, the generator writes, the agent checks) still holds.
- **No internet:** run the showcase page with `--offline` and skip the AWS part.
