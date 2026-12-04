**Part 1.** The quadratic-cost graphs match the chapter. When the neuron starts at w = b = 0.6/0.9, it learns right away. When it starts at w = b = 2.0, it is much *more* wrong, yet after 150 epochs its cost has only dropped from 0.482 to 0.436. The cost only falls sharply around epoch 200, because σ′(z) ≈ 0 while the output is stuck near 1. Switching to cross-entropy removes σ′(z) from the gradient, and the cost starts falling from the very first epoch.

**Experiment A (1,000 images, no regularization) — overfitting begins around epoch 15–20.**
* Evaluation cost bottoms out at **epoch 6** (0.760) and then climbs steadily all the way to 1.167 at epoch 400.
* Test accuracy peaks at **epoch 20** (87.68%) and then flattens or drifts down slightly (87.12% at the end).
* Training accuracy hits **100% at epoch 19** and stays there, and training cost keeps falling toward 0.
* From about epoch 20 on, the network is just memorizing its 1,000 images. Everything it learns after that doesn't generalize. Using the evaluation cost as the signal, overfitting starts even earlier, around epoch 6–15. That matches Nielsen's observation that cost and accuracy disagree a little about the exact point.

**Experiment B (1,000 images, λ = 5) — regularization stops the memorizing.**
* Training accuracy never reaches 100%. It levels off around 95%, so the train–test gap shrinks from 12.9 to 8.1 points.
* Evaluation cost no longer rises over time. It hovers around 1.0 for all 400 epochs.
* The cost is noise. λ = 5 is a heavy penalty for only 1,000 images, because the weight decay per step, 1 − ηλ/n, scales with 1/n. So test accuracy bounces around a lot (mean 85.9% ± 1.1 over the last 100 epochs). Its best epoch (88.13%) beats A, but on average it is similar to A. With this little data, regularization prevents overfitting but can't make up for the missing data.

**Experiment C (50,000 images, λ = 5) — essentially no overfitting.**
* Training accuracy (≈97%) and test accuracy (≈96%) stay within about 1 point of each other for all 400 epochs.
* Test accuracy is about 9 points higher than A or B (96.6% best, 95.9% final), and the curve is smooth and flat after about epoch 20.
* Evaluation cost is lowest at epoch 1 (0.810). After that it stays flat at about 0.95–0.97 rather than steadily climbing like A's. Part of that early rise is the L2 term (λ/2n)·Σw², which is computed with n = 10,000 test images. It grows as the weights settle into their regularized size. It isn't a sign of overfitting.

**Conclusion.** With 1,000 training images and no regularization, overfitting sets in after only about 15–20 epochs, the point where the network has memorized the training set. L2 regularization (B) keeps the network from memorizing and stops the evaluation cost from rising, but it doesn't add accuracy. More data (C) is what actually fixes the problem: with 50× more images, the train/test gap nearly disappears, and accuracy jumps from about 87% to about 96%.
