# Train and Test the NLP Knowledge Assistant

Use this guide for a hands-on demonstration of teaching the assistant a new answer, adding intent training examples, retraining the intent classifier, and testing the results.

## Before you start

1. Start the Flask app and open `http://127.0.0.1:5000/`.
2. In Chat, ask:

   ```text
   What is data augmentation in machine learning?
   ```

   This is not one of the existing knowledge-base questions, so the chatbot should be unsure and record it for the unanswered-question list.
3. Open **Train Assistant** and unlock it with the configured admin password. The local default is `admin123` unless `ADMIN_PASSWORD` was set before starting the server.

## Exercise A: Train the knowledge base with a new answer

Knowledge-base training means adding the facts and questions that the retrieval system can answer. It does **not** require retraining the intent classifier.

In **Unanswered Questions**, click **Add answer** for the data-augmentation question. Enter the following:

**Topic**

```text
Data Augmentation
```

**Question variations** — enter one per line:

```text
What is data augmentation in machine learning?
Why do machine learning models use data augmentation?
How can modified training examples help a model generalize?
```

**Answer**

```text
Data augmentation creates varied versions of training examples to increase the diversity of a dataset. It can help a model generalize better and reduce overfitting, especially when the original dataset is small.
```

**Example**

```text
For image classification, training images can be flipped, rotated, or slightly cropped to create additional examples.
```

**Related topic:** select `Supervised Learning`.

Click **Save**. The new topic should appear in the knowledge-base list. The retrieval index is refreshed as part of the save; no server restart is needed.

### Test the new knowledge

Use the Train Assistant **Test Box** with:

```text
Why do machine learning models use data augmentation?
```

Check that the result identifies **Data Augmentation** as the matched topic and shows a similarity score. Then ask the same question in Chat and check that the chatbot responds with the answer and example above. The Test Box uses dry-run processing; the Chat test is saved to history.

## Exercise B: Add intent training examples

Intent training teaches the classifier to recognize what kind of message the user sent. In **Intent Examples & Retraining**, select each intent and add the corresponding sentence below. Add one at a time using **Add Example**.

| Select this intent | Add this new example sentence |
|---|---|
| `greeting` | `Good day, assistant, I am ready to begin` |
| `small_talk` | `I appreciate your help with my studies today` |
| `domain_question` | `Can you explain data augmentation in machine learning` |
| `follow_up` | `Could you provide more detail about the last answer` |
| `memory_query` | `Which subject did I ask you about most recently` |
| `goodbye` | `I have finished my study session, goodbye for now` |

These are extra labeled examples for the selected intents. The project's original `data/intents.json` remains the training dataset; adding examples through the UI appends to that existing dataset. Examples do not change live intent predictions until retraining succeeds.

## Exercise C: Retrain the intent classifier

After adding the example sentences:

1. Click **Retrain Model**.
2. Wait for the loading state to finish.
3. Review the displayed accuracy, weighted precision, weighted recall, F1-score, and last training time.
4. Retraining evaluates the data using a stratified 80/20 train/test split, then fits the saved production model on all current intent examples.

The project requires at least eight non-empty example sentences for every intent before retraining. The existing dataset already provides examples for all six intents. If a sentence is already used by any intent, the app rejects it as a duplicate.

## Exercise D: Test the intents and chatbot behavior

After retraining, try these messages in Chat and compare the displayed intent label with the expected intent:

| Test message | Expected intent |
|---|---|
| `Good day, assistant, I am ready to begin` | `greeting` |
| `I appreciate your help with my studies today` | `small_talk` |
| `Can you explain data augmentation in machine learning` | `domain_question` |
| `Could you provide more detail about the last answer` | `follow_up` |
| `Which subject did I ask you about most recently` | `memory_query` |
| `I have finished my study session, goodbye for now` | `goodbye` |

Intent classifiers predict from examples, so the expected intent is the label to verify—not a guarantee of a particular confidence score. If a result is unexpected, add more representative examples to that intent and retrain again.

## More test questions

Use these in the Train Assistant **Test Box** or the Text Processing tab to inspect intent, matched topic, and similarity without adding a chat-history message:

| Question | Expected retrieval result |
|---|---|
| `How does supervised learning use labeled data?` | `Supervised Learning` |
| `What is the difference between precision and recall?` | `Accuracy, Precision and Recall` |
| `How do transformers use self-attention?` | `Transformers and Attention` |
| `What is the best recipe for chocolate cake?` | Usually below the retrieval threshold; treated as unanswered |

## Dataset file reference

- `data/intents.json` is the live labeled training data used when the admin clicks **Retrain Model**.
- `data/knowledge_base.json` is the live topic-and-answer dataset used for retrieval.
- `data/demo_intents_train.json`, `data/demo_intents_test.json`, and `data/demo_retrieval_test.json` are standalone sample datasets for command-line evaluation. They are not automatically imported into the live app.

To evaluate those standalone demo datasets instead of using the Train Assistant UI, run this from the project folder:

```powershell
python evaluate_demo_dataset.py
```

That command uses a temporary model and does not replace the live model or edit the application's training files.
