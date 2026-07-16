"""Word2vec CBOW (Continuous Bag-of-Words) from first principles.

Goal: learn a dense vector (embedding) for every word such that words used in
similar contexts end up with similar vectors.

The model predicts a CENTER (target) word from its surrounding CONTEXT words.
After training, the input weight matrix W1 holds the learned embeddings.

Network (one training example):
    context words (one-hot) -> [W1] -> averaged hidden vector h -> [W2] -> logits u
    -> softmax -> predicted probability over the vocabulary

Only numpy is used; the forward and backward passes are written out by hand.
"""

import numpy as np

# The tiny "corpus". Real word2vec trains on millions of sentences; we use one
# sentence so the whole pipeline stays small enough to inspect by hand.
CORPUS = "this is a great book"
# Context window: how many words on EACH side of the target count as context.
# WINDOW=1 means "this is a great book" yields pairs like [this, a] -> "is".
WINDOW = 1
# Dimensionality of the learned word vectors. Larger = more capacity, but with
# only 5 words we keep it modest so the matrix stays easy to read.
EMBEDDING_DIM = 10
EPOCHS = 2000
LEARNING_RATE = 0.1
# Fixed seed so the random weight init (and thus the results) are reproducible.
SEED = 42


def softmax(x):
    # Numerically stable softmax: subtracting max(x) prevents overflow in exp().
    e = np.exp(x - np.max(x))
    return e / e.sum()


def build_vocab(tokens):
    # Sorted unique words -> the model's output classes.
    vocab = sorted(set(tokens))
    # Map each word to an integer index (its row in W1 / column in W2).
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    idx_to_word = {i: w for w, i in word_to_idx.items()}
    return vocab, word_to_idx, idx_to_word


def generate_cbow_data(tokens, window):
    # Slide a window across the sentence. For each valid center position i,
    # the context is the word `window` before and `window` after it, and the
    # target is the word at i. The first/last `window` words have no full
    # context on one side, so they are skipped as targets.
    data = []
    for i in range(window, len(tokens) - window):
        context = [tokens[i - window], tokens[i + window]]
        target = tokens[i]
        data.append((context, target))
    return data


def cosine_similarity(a, b):
    # Cosine of the angle between two vectors. 1 = same direction, 0 =
    # unrelated, -1 = opposite. Scale-invariant, so it ignores vector length
    # and measures pure "direction" (topic/usage) similarity.
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


def main():
    tokens = CORPUS.split()
    vocab, word_to_idx, idx_to_word = build_vocab(tokens)
    vocab_size = len(vocab)
    data = generate_cbow_data(tokens, WINDOW)

    print("Corpus:", CORPUS)
    print("Vocabulary:", vocab)
    print("Training pairs (context -> target):")
    for context, target in data:
        print(f"  {context} -> '{target}'")
    print()

    rng = np.random.default_rng(SEED)
    # W1: the EMBEDDING LOOKUP TABLE. Shape (vocab_size, EMBEDDING_DIM).
    #   Row i is the vector for word i. Multiplying a one-hot vector by W1 just
    #   selects that row, so we can think of W1 as a learned dictionary.
    # W2: the OUTPUT (classification) layer. Shape (EMBEDDING_DIM, vocab_size).
    #   Turns the hidden vector into a score for every word in the vocab.
    # Small random init (* 0.01) keeps initial activations near zero so softmax
    # starts roughly uniform and gradients are well-behaved.
    W1 = rng.standard_normal((vocab_size, EMBEDDING_DIM)) * 0.01
    W2 = rng.standard_normal((EMBEDDING_DIM, vocab_size)) * 0.01

    for epoch in range(EPOCHS):
        total_loss = 0.0
        for context, target in data:
            context_idx = [word_to_idx[w] for w in context]
            target_idx = word_to_idx[target]

            # ---- FORWARD PASS ------------------------------------------------
            # Hidden vector = average of the context words' embeddings.
            # W1[context_idx] selects the rows for the context words; averaging
            # is the "bag of words" step that discards word order. (CBOW = the
            # context is treated as an unordered bag.)
            h = np.mean(W1[context_idx], axis=0)
            # Project the hidden vector to a score (logit) for every vocab word.
            u = h @ W2
            # Convert logits to a probability distribution over the vocabulary.
            y_pred = softmax(u)
            # Cross-entropy loss for the true target word. We add 1e-9 to avoid
            # log(0). Lower loss means the model assigns more probability to the
            # correct center word.
            loss = -np.log(y_pred[target_idx] + 1e-9)
            total_loss += loss

            # ---- BACKWARD PASS (manual backpropagation) ----------------------
            # Gradient of cross-entropy + softmax w.r.t. the logits u.
            # This is the classic result: dL/du = y_pred - one_hot(target).
            # It is positive for wrong words we over-predicted and negative for
            # the true word we under-predicted.
            du = y_pred.copy()
            du[target_idx] -= 1.0

            # Gradient for W2: outer product of hidden vector and output error.
            # h is (dim,), du is (vocab,), so outer() gives shape (dim, vocab).
            grad_W2 = np.outer(h, du)

            # Push the output error back through W2 to get the gradient at the
            # hidden vector. We divide by the number of context words because h
            # was their average, so each context word is responsible for 1/n of dh.
            dh = (du @ W2.T) / len(context_idx)

            # Gradient for W1: each context word's row gets the SAME hidden
            # gradient dh (they were averaged). np.add.at scatters dh into the
            # rows listed in context_idx, summing if an index repeats.
            grad_W1 = np.zeros_like(W1)
            np.add.at(grad_W1, context_idx, dh)

            # ---- GRADIENT-DESCENT PARAMETER UPDATE --------------------------
            # Move each weight a small step opposite its gradient.
            W1 -= LEARNING_RATE * grad_W1
            W2 -= LEARNING_RATE * grad_W2

        if epoch % 400 == 0 or epoch == EPOCHS - 1:
            print(f"epoch {epoch:4d}  loss {total_loss:.4f}")

    print()
    # The embeddings ARE the rows of W1. (W2 also learned per-word info in its
    # columns, but the convention is to report W1.)
    print("Learned embeddings (rows of W1):")
    for i, word in enumerate(vocab):
        print(f"  {word:6s} {np.round(W1[i], 3)}")

    print()
    # Pairwise cosine similarities let us see the word2vec hypothesis in action:
    # words that appeared in similar contexts should be similar. In this corpus
    # "is" and "great" both flank the word "a", so they learn near-identical
    # vectors (similarity ~1.0) even though they are unrelated in meaning.
    print("Cosine similarity matrix:")
    header = "        " + "  ".join(f"{w:>6s}" for w in vocab)
    print(header)
    for i, wi in enumerate(vocab):
        row = [f"{cosine_similarity(W1[i], W1[j]):6.2f}" for j in range(vocab_size)]
        print(f"{wi:6s}  " + "  ".join(row))


if __name__ == "__main__":
    main()
