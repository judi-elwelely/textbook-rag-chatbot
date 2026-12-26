# Evaluation results

Model: Groq · openai/gpt-oss-120b

| Measure | Result |
| --- | --- |
| Right page found in the top 4 | 12/12 |
| Right page ranked first | 12/12 |
| Correct answers (all expected facts present) | 12/12 |
| Answers with a page reference | 12/12 |
| Average relevance (question–answer similarity) | 0.74 |
| Unrelated questions refused | 8/8 |
| Average time per question | 2.6 s |

| # | Question | Result | Similarity | Answer |
| --- | --- | --- | --- | --- |
| 1 | What is the difference between the weight and the bias of a neuron? | Pass | 0.771 | The weight w scales (multiplies) each incoming signal, determining how strongly that input influences the neuron, while the bias b is added after the weighted sum, shifting the activation threshold up or down (making the neuron more or less likely to fire) [1]. |
| 2 | What does the ReLU activation function return? | Pass | 0.615 | The ReLU activation function returns the larger of 0 and the input value, i.e., ReLU(x) = max(0, x) [1][4]. |
| 3 | Who introduced the perceptron and when? | Pass | 0.574 | Frank Rosenblatt introduced the perceptron in 1957 [1]. |
| 4 | What is backpropagation? | Pass | 0.649 | Backpropagation is a supervised learning algorithm that trains neural networks by iteratively adjusting the weights and biases of all neurons to reduce the difference between predicted outputs and target values; it does this by computing how errors depend on each parameter and updating them starting from the output layer and moving backward through the network [4]. It is fundamentally an optimization process that seeks to minimize error (loss) and improve prediction accuracy [1]. |
| 5 | What is an epoch in neural network training? | Pass | 0.509 | An epoch is one complete training cycle in which the network’s weights and biases are updated after processing the entire training dataset once [1]. |
| 6 | What are the vanishing and exploding gradient problems? | Pass | 0.493 | The exploding-gradient problem occurs when the feedback-loop weights in an RNN become very large, causing gradients to grow huge and making gradient-descent updates overly large and unstable [1][5]. The vanishing-gradient problem happens when those connecting weights are too small, so during training the gradients shrink toward zero, preventing the network from learning long-range dependencies [5]. |
| 7 | How does an LSTM network overcome the problems of a simple RNN? | Pass | 0.664 | LSTM networks include special memory-cell structures that preserve information over long time spans, which lets them avoid the exploding-gradient and vanishing-gradient issues that simple RNNs suffer from [1]. |
| 8 | What do pooling layers do in a CNN? | Pass | 0.782 | Pooling layers down-sample the feature maps produced by the convolutional layers, reducing the spatial dimensions of the data while preserving the most important information (e.g., via averaging or voting) [1]. |
| 9 | What is semantic segmentation? | Pass | 0.701 | Semantic segmentation is a computer-vision task that assigns a semantic label to every pixel in an image, dividing the image into meaningful regions or segments. It provides pixel-level understanding of a scene, unlike image classification which gives a single label for the whole image [2]. Each pixel’s label indicates the object or category it belongs to (e.g., person, vehicle, road) and the result is a segmented image with distinct colors or labels for different regions [3]. |
| 10 | Who created ELIZA? | Pass | 0.348 | ELIZA was created by Joseph Weizenbaum at MIT [1]. |
| 11 | When was the Transformer architecture introduced and in which paper? | Pass | 0.436 | The Transformer architecture was introduced in 2017 in the paper “Attention Is All You Need” by Ashish Vaswani et al. [3] |
| 12 | What are the steps of speech recognition? | Pass | 0.589 | 1. Acoustic Analysis – converting the speech signal into feature vectors using deep-learning techniques. [1] 2. Language Modeling – analyzing the linguistic structure (grammar, vocabulary, context) to recognize words and phrases. [1] 3. Decoding – matching the acoustic and linguistic features to the most likely word or phrase sequence. [2] |
| 13 | Who won the 2022 FIFA World Cup? | Pass | 0.193 | I could not find this in the chapter, so I will not guess. Please ask about a topic the chapter covers. |
| 14 | What is the capital of Egypt? | Pass | 0.149 | I could not find this in the chapter, so I will not guess. Please ask about a topic the chapter covers. |
| 15 | How does photosynthesis work in plants? | Pass | 0.29 | I could not find this in the chapter, so I will not guess. Please ask about a topic the chapter covers. |
| 16 | What is the time complexity of quicksort? | Pass | 0.259 | I could not find this in the chapter, so I will not guess. Please ask about a topic the chapter covers. |
| 17 | What is dropout regularization? | Pass | 0.321 | I could not find this in the chapter, so I will not guess. Please ask about a topic the chapter covers. |
| 18 | How does the K-means clustering algorithm work? | Pass | 0.288 | I could not find this in the chapter, so I will not guess. Please ask about a topic the chapter covers. |
| 19 | How does batch normalization help a neural network? | Pass | 0.467 | I could not find this in the chapter, so I will not guess. Please ask about a topic the chapter covers. |
| 20 | How do generative adversarial networks (GANs) work? | Pass | 0.457 | I could not find this in the chapter, so I will not guess. Please ask about a topic the chapter covers. |
