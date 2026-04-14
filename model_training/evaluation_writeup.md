I worked with the DevOps instruction dataset already included in the repository because it fits the target task much better than a general-purpose chat dataset. The pipeline transforms 580 chat-style examples into Alpaca-style instruction data and uses a 90/10 train-validation split, leaving 58 examples for validation. For evaluation, the script selects 20 prompts from that held-out set. This keeps the comparison manageable and easy to repeat, while still covering a good range of prompt types, including best practices, troubleshooting, metrics, and tool-related questions.

The checked-in LoRA adapter uses a rank of 16 and an alpha of 16. 
For a small instruction-tuning task, this is a fairly balanced setup. It is large enough to help the model adjust to the DevOps-specific style and wording used in the repository, but not so large that the adapter becomes unnecessarily bulky or starts overfitting a limited dataset. Setting alpha equal to rank also keeps the scaling simple and avoids overly strong updates when training on just 522 examples.







