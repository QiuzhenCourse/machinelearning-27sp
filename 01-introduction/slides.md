name: start
part: Cover
figure: cover | Learning a rule from labeled examples
# Introduction to<br>Machine Learning

**Spring 2027**

Undergraduate Machine Learning

???

A program could store every training photograph and still fail to recognize a dog it has never seen. What would count as evidence that it had learned something useful? We will follow one classifier from its first examples to its first mistake.

MLR refers to the second edition of *Machine Learning Refined*. DLWP refers to the third edition of *Deep Learning with Python*. Captions distinguish textbook figures from demonstrations based on estimated coordinates or synthetic data.

---

name: contents
part: Outline
# Chapter outline

- [1.1 Introduction](#sec-1-1) What does a machine learn?
- [1.2 Distinguishing cats from dogs](#sec-1-2) How do images become predictions?
- [1.3 Types of learning problems](#sec-1-3) What output do we need?
- [1.4 Generalization](#sec-1-4) Why do predictions fail on new data?
- [1.5 Mathematical optimization](#sec-1-5) How do we choose the parameters?
- [1.6 Conclusion](#sec-1-6) What can one error teach us?

???

We start with a decision about one animal. We then change the task while keeping the data in mind. After comparing several applications, we return to the misclassified dog to investigate generalization. Finally, we examine how optimization lets us fit models for different tasks.

By the end of the chapter, you should be able to explain why a perfect fit to a training set leaves an important question unanswered.

---

name: sec-1-1
part: 1.1 Introduction
figure: learn | A learning algorithm produces a model for future inputs.
# 1.1 Introduction

**Machine learning** uses algorithms to fit models to observations. A model can describe a pattern or predict an outcome.

Examples include object detection, speech recognition and sales forecasting.

*Learning goals* Identify the stages of learning, distinguish tasks and explain the roles of optimization and generalization.

> How can a machine learn from a finite sample and make reliable predictions on unseen data?

???

It is difficult to write explicit rules for every combination of pose, lighting and breed in a photograph. A learning algorithm uses examples to determine some of those rules. People still define the task, collect observations and decide how to judge the result.

**Training and prediction.** Training takes a collection of examples and returns a fitted model. At prediction time the model processes an individual input. For tasks concerned with structure, the output may instead describe relationships among observations.

A useful test of your understanding is to identify the features and labels in a new application, name the task, and explain which evidence would reveal underfitting or overfitting.

Keep one question open. If all the test photos came from another shelter, what might change? We return to the same cats and dogs in Chapter 14.

---

name: sec-1-2
part: 1.2 Distinguishing Cats from Dogs: A Machine Learning Approach
figure: m1 | MLR Fig. 1.1 · Labeled training images
# 1.2 Distinguishing cats from dogs

Children learn from examples and eventually recognize animals they have never encountered.

A computer receives a new photograph and chooses between two classes, cat and dog. This is **classification**.

We will collect data, design features, train a model and validate it.

???

Children can learn to recognize an animal before they know its scientific classification. The analogy concerns learning from examples. It does not require people and machines to use the same mechanism.

The blue borders identify cats and the red borders identify dogs for the reader. The classifier should see the photographs without the colored borders. Otherwise it could exploit a cue that gives away the answer and disappears at prediction time.

---

name: collection
sub: Data collection
figure: m1 | MLR Fig. 1.1 · Six cats and six dogs
# Data collection: What counts as an example?

Each photograph is a **sample**. Its known class is the **label**. The examples used to fit the model form the **training set**.

Each class has six examples. Equal counts tell us little about the diversity within each class.

A hundred shots of one dog can add little variety in breed or ear shape.

???

Suppose the goal is to recognize new animals. Images of different breeds, ages and poses may then provide more information than many near-duplicates. Balanced class counts alone tell us little about diversity within a class.

Write $\mathcal D_{\mathrm{tr}}=\{(x_i,y_i)\}_{i=1}^{12}$. The index $i$ identifies an example. Here $x_i$ denotes a photograph and $y_i$ its class. We will soon replace each photograph by a numerical representation.

---

name: design
sub: Feature design
figure: m2 | MLR Fig. 1.2 · Nose size and ear shape
# Feature design: What should we keep?

A **feature** is an attribute we extract from a sample. Consider two measurements.

- Nose size relative to the head.
- Ear shape, from round to pointed.

Relative size reduces the effect of camera distance. These features discard background color and position.

???

As the animal approaches the camera, its nose and head both occupy more pixels. A ratio of sizes partly compensates for this change. Perspective, a side view or an obstruction can still affect the measurement.

The textbook assumes we can extract these features reliably. In practice we would need to locate the head, nose and ears, specify a measurement procedure and decide what to do if an ear is hidden.

---

name: space
sub: Feature design
figure: m2 | MLR Fig. 1.2 · Each image has two coordinates.
# Feature space: From a photograph to a point

Let $x_1$ measure relative nose size and $x_2$ measure how pointed the ears are. Together they form a **feature vector**.

$$\mathbf x=(x_1,x_2)^\mathsf T\in\mathbb R^2$$

The cats occupy the upper left and the dogs the lower right. Distinct images can map to the same point.

???

The set of possible vectors is the feature space. Each thumbnail marks the position of one animal. Here the subscripts 1 and 2 index features. We can write $\mathbf x_i$ for the entire vector of the $i$th animal.

**Information loss.** A deterministic classifier that receives identical vectors must give identical predictions. If the true labels differ, at least one prediction will be wrong. A more complex model cannot recover information discarded by the representation.

---

name: training
sub: Model training
figure: m3 | MLR Fig. 1.3 · Blue predicts cat, red predicts dog.
# Model training: A linear decision boundary

A **model** maps features to a prediction. Consider the line

$$x_2=a x_1+b.$$

Predict cat above the line and dog elsewhere. The slope $a$ and intercept $b$ are the model **parameters**.

Several lines separate the training classes perfectly.

???

The decision boundary separates regions with different predictions. With score $s=x_2-a x_1-b$, our rule predicts cat when $s>0$ and dog when $s\leq0$. This convention resolves ties on the line.

**Training** selects parameters within a family of models. The gap between the two groups allows some movement of the boundary without changing any training prediction. A new point in that gap may receive different predictions from two equally accurate training rules.

---

name: boundary
sub: Model training
figure: cats | Coordinates estimated from MLR Figs. 1.2 and 1.5, scaled to 0–1
# Decision boundaries: How many lines fit perfectly?

Keep $a=1$ and vary $b$. Watch the line move relative to the training points.

$$x_2>a x_1+b\ \Rightarrow\ \text{cat}$$

Compare $b=0$ with $b=-0.2$. Reveal the validation set. Which predictions change?

???

Blue marks true cats and red marks true dogs. Circles indicate training examples, diamonds indicate validation examples, and rings flag errors. The coordinates are visual estimates on a common, dimensionless scale.

**Check the score.** At $a=1,b=0$, all 12 training images are correct. A dog with coordinates $(0.35,0.86)$ has score $0.86-0.35=0.51$ and is classified as a cat. At $b=0.55$ all six validation images are correct but only nine training images are correct.

**Compare two perfect training fits.** Moving the intercept from 0 to $-0.2$ leaves training accuracy unchanged and reduces the number of correct validation predictions from five to four.

---

name: validation
sub: Model validation
figure: m4 | MLR Fig. 1.4 · Six previously unseen photographs
# Model validation: Withhold the answers

Fix the feature extraction procedure and the fitted classifier before showing them new images.

The **validation set** has known labels. Withhold them during prediction and use them to check the results.

Inspect the ears and nose of the animal in the lower right.

???

The upper row shows three cats and the lower row three dogs. The Boston terrier in the lower right has a small nose and pointed ears, a combination common among the training cats.

Split the data before estimating any preprocessing statistics. If the intended use involves new animals, keep all photographs of a given animal in the same split. Otherwise we might measure recognition of a familiar individual.

---

name: accuracy
sub: Model validation
figure: m5 | MLR Fig. 1.5 · The arrow marks the misclassified dog.
# Why did the model call a Boston terrier a cat?

The terrier lies among the cats in feature space. The model identified all three cats and two of the three dogs correctly.

$$\text{Training accuracy}=\frac{12}{12}=100\%$$

$$\text{Validation accuracy}=\frac{3+2}{6}\approx83.3\%$$

One miss in six costs 16.7 percentage points. It does not establish overfitting.

???

Accuracy is the fraction of evaluated examples classified correctly. The validation error rate is $1/6$, about 16.7%. One additional error would reduce accuracy to about 66.7%. With six observations, the estimate is sensitive to which animals happened to be sampled.

The training set may lack dogs of this kind, or the two features may provide insufficient information. Measurement error and the way we chose the model also deserve scrutiny. We need more representative evidence to distinguish these explanations.

Save one explanation for the terrier error and one observation that could disprove it. If the background is the cue, what should happen when the same dog is photographed elsewhere? Keep this prediction for Chapter 14.

---

name: split
sub: Model validation
figure: split | Disjoint sets. Sizes vary by application.
# Three datasets for three decisions

**Training set.** Fit the parameters, such as the position of a line.

**Validation set.** Compare alternatives, such as adding another feature.

**Test set.** Evaluate the chosen procedure on independent examples after all choices are fixed.

???

A model can indirectly adapt to data through our decisions. Among many boundaries, the one with the best validation score may happen to fit incidental patterns in those particular examples. Reporting the best validation score as final performance can therefore be optimistic.

Repeatedly adjusting the model after seeing test results turns the test set into another validation set. We would need fresh independent examples for the final evaluation. The cat and dog illustration supplies training and validation examples only.

A sample is one observation. A feature describes it, a label supplies the supervised target. If several photographs show the same animal, keep them together when evaluating performance on new animals.

---

name: pipeline
sub: Pipeline
figure: m6 | MLR Fig. 1.6 · Apply the same features to both sets.
# From one error back to the learning process

1. **Collect data.** Include a wider range of breeds.
2. **Design features.** Consider muzzle shape.
3. **Train models.** Compare straight and curved boundaries.
4. **Validate.** Compare predictions on held-out examples.

> Two photographs have identical features but different labels. Can a new boundary separate them?

???

The terrier suggests two different remedies. If a breed is absent from training, collect more representative examples. If different animals share exactly the same vector, collect additional information that helps distinguish them.

A more elaborate boundary can only use information already present in the input. For a controlled comparison, change one factor at a time, keep the validation data and metric fixed, and reserve the test set for the final decision.

---

name: sec-1-3
part: 1.3 The Basic Taxonomy of Machine Learning Problems
figure: taxonomy | Two learning settings and four common tasks
# 1.3 The basic taxonomy of machine learning problems

First identify the information available for learning. Then specify the output.

**Supervised learning** uses input–target pairs to learn a prediction rule.

**Unsupervised learning** uses structure in the inputs to find a representation or grouping.

???

We could train on the cat and dog labels to classify new photographs. Alternatively, we could ignore the labels and group photographs by visual similarity. The groups might reflect fur color or background rather than species.

The learning problem depends on the goal and the information supplied during training. This chapter focuses on the two settings and four common tasks introduced by the textbook. Other learning settings also exist.

---

name: supervised
sub: 1.3.1 Supervised learning
figure: super | Continuous predictions and discrete decisions
# 1.3.1 Supervised learning: What is the target?

From pairs $(\mathbf x_i,y_i)$, learn a function that predicts a target for a new input.

$$\hat y=f(\mathbf x)$$

*Regression* predicts a continuous quantity, such as travel time.

*Classification* predicts a class, such as late or on time.

???

The hat marks a prediction. The true target is $y$. Supervision means that target information is available in the training examples. The input might be a scalar, several attributes or an image representation.

Coding late as 1 and on time as 0 leaves the decision categorical. A model may first estimate the probability of arriving late. By contrast, if the target is minutes of travel, an error of ten minutes is materially different from an error of one minute.

---

name: classification
sub: 1.3.1 Supervised learning
figure: m10 | MLR Fig. 1.10 · Color encodes class membership.
# Classification: Which class does the new point belong to?

The target takes values in a finite set. With two possible classes, we have **binary classification**.

Both axes represent input features. A line divides the plane into prediction regions.

Locate the new point using its two measured features.

The point falls in the blue region, so the model predicts blue.

???

Read the four panels in order. The observed class labels guide the choice of a line. The unknown point has two measured features. Once we know which side contains the point, we can assign its label.

In higher dimensions, a linear decision boundary can be a hyperplane. A nonlinear classifier can produce a curved boundary. In the next figure a line plays a different role because the vertical axis will represent a target value.

---

name: revenue
sub: 1.3.1 Supervised learning
figure: m7 | MLR Fig. 1.7 · Revenue on the horizontal axis, share price on the vertical
# Regression: Estimating share price from revenue

**Regression** predicts a continuous output.

1. Observe revenue and share price for ten companies.
2. Fit a line to the overall trend.
3. Locate a new company's revenue.
4. Read off the predicted share price.

???

Each dot represents a company. If $x$ denotes revenue and $y$ denotes share price, the fitted line gives $\hat y_*=a x_*+b$ for a company with revenue $x_*$. Move vertically from the observed revenue to the line, then horizontally to the price axis.

The residual is $y_i-\hat y_i$. Its magnitude is the vertical distance from the point to the line. A prediction is available before the actual share price is known, but its error cannot yet be computed. This toy dataset illustrates the geometry of regression.

---

name: debt
sub: 1.3.1 Supervised learning
figure: m8 | MLR Fig. 1.8 · Quarterly observations, 2006–2014, trillions of US dollars
# Example 1.1: The rise of US student loan debt

Time is the input. Outstanding student loan debt is the continuous target.

The observations rise from roughly 0.4 to 1.1 trillion dollars over eight years.

The **slope** describes the average change per unit of time. Extending the line assumes that the trend persists.

???

**Estimate from the graph.** Using the endpoints gives $(1.1-0.4)/8=0.0875$ trillion dollars per year, or about 87.5 billion dollars per year. A fitted line using every quarter may have a slightly different slope.

Predicting beyond the observed range is extrapolation. Changes in tuition, enrollment, repayment or policy could alter the trend. To evaluate a forecast, reserve later observations and fit the model using only earlier data.

Save the last observed year. In Chapter 5 we will extrapolate to 2030. Chapter 14 will hide later observations to see which assumptions held over a known period.

---

track: 机动
name: kleiber
sub: 1.3.1 Supervised learning
figure: m9 | MLR Fig. 1.9 · Log body mass and log metabolic rate
# Example 1.2: Kleiber’s law

For body mass $M$ and total metabolic rate $B$, an empirical scaling law gives

$$B=cM^{3/4},\qquad c>0.$$

Taking logarithms yields a linear relation.

$$\log B=\log c+\tfrac34\log M$$

At 16 times the mass, total metabolic rate rises eightfold. The rate per unit mass falls by half.

???

Take logarithms in the same base for positive $B$ and $M$ measured in fixed units. The product becomes a sum and the exponent becomes the slope. The slope of about $3/4$ describes an empirical trend with scatter.

**Check by hand.** With $c$ fixed, $B(16M)/B(M)=16^{3/4}=2^3=8$. The rate per unit mass is $B/M=cM^{-1/4}$. Its ratio is $8/16=1/2$. Total metabolic rate rises while the rate per unit mass falls.

A straight line in log coordinates corresponds to a power law in the original coordinates. Minimizing squared differences on these two scales generally gives different fits.

---

track: 机动
name: business
sub: 1.3.1 Supervised learning
# Examples 1.3–1.4: Sales and industrial performance

**Define the prediction time, the information available then and the quantity of interest.**

| Application | Available inputs | Target |
|---|---|---|
| 1.3 Film revenue | Trailer searches and discussion before release | Opening weekend revenue |
| 1.4 Pricing | Floor area, location and building age | Sale price |
| Vehicle design | Mass and powertrain configuration | Fuel use per unit distance |

Reviews posted after the opening weekend would leak future information into the prediction.

???

**Example 1.3.** A film's success has several possible definitions. Predicting revenue is regression. Predicting whether revenue exceeds a fixed threshold is classification. Features must be available when the prediction is made.

**Example 1.4.** The textbook discusses consumer prices and the relation between vehicle design and performance. The table gives concrete choices of variables. Compare prices on a common basis and fuel use under comparable conditions. A predictive association alone cannot show that changing a component causes fuel use to fall.

---

name: detect
sub: 1.3.1 Supervised learning
figure: m11 | MLR Fig. 1.11 · A window in the image becomes a point in feature space.
# Example 1.5: Object detection with local classifiers

**Object detection** asks what is present and where it is.

- Extract features from a small image window.
- Classify the window as face or nonface.
- Repeat across locations and scales.

A single label for the whole picture would lose the locations of the faces.

???

In a sliding-window detector each candidate rectangle is an input. Map it to a point in the feature space on the right, classify the point, then map a positive result back to the position of the original window.

Several neighboring windows may contain the same face. Other windows may show only part of one. A working detector needs a way to combine duplicate detections and a measure of localization quality.

---

track: 机动
name: diagnosis
sub: 1.3.1 Supervised learning
figure: m12 | MLR Fig. 1.12 · Brain images from the ADHD study cited in the text
# Example 1.6: Computer-aided diagnosis

Each participant contributes measurements derived from functional magnetic resonance imaging (fMRI).

Use the study labels to learn a rule that distinguishes cases from controls.

**Split by participant** to evaluate predictions for people unseen during training.

???

The example concerns a study of attention-deficit/hyperactivity disorder (ADHD). Inputs can summarize activity in different brain regions. The labels indicate study groups. The colored regions in this illustration alone cannot establish an individual diagnosis.

Slices from one participant share anatomy and acquisition conditions. Splitting by slice can place the same person on both sides of the split, inflating apparent performance. Scanner, site and population differences may also be associated with the study groups.

---

name: digits
sub: 1.3.1 Supervised learning
figure: m13 | MLR Fig. 1.13 · Different ways to write each digit
# Example 1.7: Handwritten digit recognition

Given an image of one digit, predict one of ten labels.

$$y\in\{0,1,\ldots,9\}$$

This is **multiclass classification**. A single digit can have many forms.

Under a count of mistakes, reading 7 as 8 costs as much as reading it as 1.

???

Reading a postal code involves recognizing each digit. The numerical difference between two labels need not measure the visual similarity of the corresponding shapes. If every misclassification costs one unit, the two errors are equally expensive.

Compare the slant, curvature and thickness within each column. Then look for similar shapes across columns. A representation should capture useful differences across classes while tolerating variation within a class.

---

track: 机动
name: applications
sub: 1.3.1 Supervised learning
# More examples: Binary decisions across domains

**The input changes across applications. Each task still requires a choice between two classes.**

| Application | Input | Possible labels |
|---|---|---|
| Sentiment analysis | A product review | Positive, negative |
| Spam detection | Message text and sender information | Spam, legitimate |
| Credit risk | Credit history at application time | Default, no default within a fixed period |

If only one transaction in 1,000 is fraudulent, always predicting “legitimate” achieves 99.9% accuracy and misses the only fraud.

???

A binary sentiment task needs a policy for neutral or mixed reviews. A spam filter must balance missed spam against legitimate messages it blocks. In both settings, the cost of one type of error may differ from the other.

In lending, a default prediction can inform a decision about granting a loan. The decision also depends on costs. For fraud detection, inspect both missed cases and false alarms. The one-in-a-thousand rate is an illustrative assumption.

---

name: unsupervised
sub: 1.3.2 Unsupervised learning
figure: unsuper | Two views of the same observations
# 1.3.2 Unsupervised learning: Finding structure

We observe $\mathbf x_1,\ldots,\mathbf x_n$ without a target label for each input.

**Dimensionality reduction** seeks fewer coordinates that preserve useful structure.

**Clustering** seeks groups of similar observations under a chosen representation.

???

Set aside the labels on the handwritten digits. We can look for directions along which handwriting varies, or group images with similar visual properties. The former provides a compact representation for each image. The latter assigns group membership.

Evaluation still requires a criterion. For example, measure reconstruction error, examine how stable the groups are under small data changes or check whether retrieval improves. Different criteria can favor different structures.

---

name: reduction
sub: 1.3.2 Unsupervised learning
figure: m14 | MLR Fig. 1.14 · Projecting onto a line or a plane
# Dimensionality reduction: What does a projection keep?

On the left, most variation lies along a line. The perpendicular deviations are small.

Keep the coordinate along the line to reconstruct an approximate position.

For $(3,1)$, projection onto the horizontal axis moves the point by 1. Projection onto the vertical axis moves it by 3.

???

Choose an origin and a positive direction on the line. A single signed number locates the projection. Returning to the plane gives a reconstructed point. The distance between the original and reconstructed points measures the error.

In our example the two possible reconstructions are $(3,0)$ and $(0,1)$. To select a line for the dataset we need to aggregate errors across observations. Chapter 8 will show how to learn such directions.

---

name: clusters
sub: 1.3.2 Unsupervised learning
figure: m15 | MLR Fig. 1.15 · Inputs on the left and possible groupings on the right
# Clustering: Which points belong together?

The upper groups are compact. In the lower example one cluster curves around another.

Assigning each point to its nearest center favors particular shapes.

The colors show a possible grouping. The algorithm receives the uncolored points.

> Why might grouping digits by handwriting style give different results from classifying them by digit?

???

A supervised classifier receives target labels. Clustering starts with the observations on the left. Cluster numbers have no intrinsic meaning. Exchanging the colors leaves the grouping unchanged.

For two fixed centers the points at equal distances form a perpendicular bisector. A straight boundary struggles to separate a curved outer group from a central one. The chosen similarity measure and model assumptions matter.

A slanted 1 and a slanted 7 might share a handwriting cluster. Their digit labels put them in different classes in the supervised task.

---

name: sec-1-4
part: 1.4 Generalization: The Goal of Machine Learning
figure: m5 | MLR Fig. 1.5 · Revisiting the terrier
# 1.4 Generalization: The goal of machine learning

**Generalization** is the ability of a model to perform well on unseen examples from the intended environment.

Our classifier fit every training example but misclassified a new dog.

We will examine overfitting, the evidence for learning and ways to improve generalization.

???

Compare candidate models on the same validation examples using the same metric. Even an excellent validation score may be misleading if camera conditions, breed frequencies or labeling rules differ in use.

Let $\ell$ denote the loss on one prediction. We want a small expected loss $R(f)=\mathbb E_{(X,Y)}[\ell(f(X),Y)]$ on new observations. The distribution is usually unknown. Held-out data provide an estimate. A small gap between training and validation losses means little if both losses are large.

---

name: capacity
sub: Underfitting and overfitting
figure: bins | Synthetic regression · Filled points train the model. Open points evaluate it.
# Underfitting and overfitting: Does a closer fit help?

<img src="assets/d1.png" alt="Loss over training time">

<small>DLWP Fig. 5.1 · Loss over training time</small>

An *underfit* model misses structure. As it *overfits*, training loss may keep falling while validation loss rises.

Vary the number of bins from 1 to 8.

???

The textbook figure shows a typical training history. The demonstration instead varies model complexity. Noise, outliers, ambiguous features and spurious correlations can increase the risk of overfitting. These factors can overlap.

**Binned regression.** Divide $[0,8)$ into equal intervals. In each interval predict the mean of the training targets. The horizontal axis gives the input and the vertical axis gives the target. Mean squared error (MSE) averages squared prediction errors.

For 1, 2, 4 and 8 bins, training MSE is 3.50, 1.25, 1 and 0. Validation MSE is 2.5625, 0.3125, 0.0625 and 1.5625. Four bins capture the main variation. Eight bins reproduce individual training fluctuations.

---

name: noise
sub: Causes of overfitting
figure: digitsNoise | DLWP Figs. 5.2 and 5.3 · Unusual images above, incorrect labels below
# Why models overfit (1): Noisy training data

**Examples: Unusual images and incorrect labels**

Some handwritten digits are difficult even for a person to read. Other images look clear but carry the wrong label.

Check the original record and verify the annotation before correcting or excluding a sample.

???

MNIST is a dataset of handwritten digits. The upper panel contains unusual examples. In the lower panel, the number below each image is its recorded label. The first image resembles a 4 but is labeled 9. Suspected mistakes warrant a second review.

**Rare handwriting can be genuine.** Removing every example that a model finds difficult can make evaluation artificially easy and leave the model poorly prepared for unusual but valid inputs.

---

name: outliers
sub: Causes of overfitting
figure: d4 | DLWP Fig. 5.4 · A smooth boundary and one that follows individual points
# Why models overfit (2): Outliers

An **outlier** differs markedly from its neighbors.

The boundary on the left tolerates a few training errors. The one on the right bends to accommodate isolated observations.

Seek fresh examples where the two boundaries disagree.

???

If most nearby observations support the smooth boundary, the extra bends may reflect training noise. If observations of the same class as the isolated point keep appearing, the point may belong to a genuine small population.

A robust fit limits the influence of individual observations on the rule. Smoothness alone does not establish accuracy. Use independent data from the intended environment to compare the alternatives.

---

name: ambiguity
sub: Causes of overfitting
figure: d5 | DLWP Fig. 5.5 · The shaded region contains examples from both classes.
# Why models overfit (3): Ambiguous features

**Two classes can occupy the same position in feature space.**

A small nose and pointed ears occur in both cats and dogs. Accurate labels cannot remove ambiguity in the measured features.

If six cats and four dogs share one vector, predicting cat for all ten gives four errors.

???

With equal costs for the two error types, predicting dog would make six mistakes. The smallest error rate for a deterministic classifier on these ten observations is therefore 40%. The calculation describes this sample. It does not establish a population probability.

A mislabeled example has an incorrect recorded answer. Here the labels may all be right. Measuring a new property such as muzzle shape may distinguish observations that previously coincided.

---

name: spurious
sub: Causes of overfitting
figure: d6 | DLWP Fig. 5.6 · Red dashes add zeros. Solid blue adds noise.
# Why models overfit (4): Rare features and spurious correlations

A fruit name appears in just one negative review. A classifier might learn to treat the name as evidence of criticism.

To study **spurious correlations**, append 784 random values or 784 zeros to each 784-dimensional MNIST image.

Both inputs have 1,568 features. Only the noise varies across samples.

???

A rare word supplies little evidence of a reliable association. With many candidate features, accidental associations can also occur for common words.

The graph plots validation accuracy against training epochs. Constant zeros cannot distinguish examples. Independent noise can happen to correlate with labels in a finite sample. In this comparison the model given noise performs worse on validation data. The experiment tests irrelevant features and does not justify discarding every rare feature.

---

name: memorize
sub: Memorization
figure: shuffle | MNIST thought experiment · Only the training labels are shuffled.
# Memorization: Has the model learned to recognize digits?

Train twice on the same images.

**Original labels.** Pair each image with its correct digit.

**Shuffled labels.** Randomly permute the labels once, then keep those pairs fixed.

A model with enough capacity can memorize either set of answers.

> If both models fit their training labels, how would you tell which one learned a transferable rule?

???

Evaluate both on the same unseen images with correct labels. With the original pairing, stroke patterns can predict labels in new images. With shuffled targets, training loss can fall without a corresponding improvement on the independent set. The diagram illustrates the procedure, without simulated training curves.

**Chance performance.** Suppose each true class is equally likely and the prediction is independent of the true class. Then the probability of a correct prediction is $\sum_{k=0}^{9}P(\hat Y=k)/10=1/10$. Accuracy on a finite validation set can differ from 10%.

---

name: coverage
sub: Improving generalization
figure: d11 | DLWP Fig. 5.11 · Sparse and dense sampling of the same structure
# Improving generalization (1): Broader training data coverage

Sparse observations can leave an important bend in the underlying pattern unobserved.

Sampling more locations constrains the shape that fits the points.

**Back to the terrier.** Include dogs of several breeds with small noses and pointed ears. Evaluate on new animals.

???

The dotted curve at the top represents the underlying structure. Many paths can pass through a few widely spaced samples. The denser observations on the right provide more evidence about the bends.

Repeated measurements at one location may reduce measurement noise. They cannot reveal what happens in an unobserved region. Assess coverage against the conditions in which predictions will be used, including rare situations where errors matter.

---

track: 机动
name: features
sub: Improving generalization
figure: d17 | DLWP Fig. 5.17 · Pixels, hand coordinates and angles
# Improving generalization (2): Curation and feature engineering

**Dataset curation.** Check duplicates, missing values, label errors and sampling bias.

**Feature engineering.** Choose a representation that makes the task easier.

To read a clock, identify its hands and measure their angles relative to the twelve o'clock mark.

???

Given the center, the orientation of the dial and the identity of the hands, measure the minute hand clockwise from twelve. An angle of $\theta$ degrees corresponds to $\theta/6$ minutes. For example, 90 degrees means 15 minutes. The original diagram uses a different angular reference.

This representation encodes geometric knowledge. A rotated clock requires a reference direction, and an obscured hand can defeat the angle extractor. Include both conditions in validation if they are likely in practice.

---

name: regularize
sub: Improving generalization
figure: d20 | DLWP Fig. 5.20 · Original model in red, L2 regularization in blue
# Improving generalization (3): Weight regularization

**Weight regularization** adds a penalty to the training objective.

$$J(\mathbf w)=L_{\rm tr}(\mathbf w)+\lambda\|\mathbf w\|_2^2$$

For equal training loss, a positive $\lambda$ favors smaller squared norms. Too much regularization can lead to underfitting.

???

Here $\|\mathbf w\|_2^2=\sum_j w_j^2$ over the weights being penalized. Vectors $(3,4)$ and $(1,2)$ have squared norms of 25 and 5. With $\lambda=0.01$ their penalties are 0.25 and 0.05. At equal training loss the latter vector gives a lower objective.

The IMDb review experiment plots validation loss against epochs. With L2 regularization the loss rises more slowly late in training. Its earliest minimum need not be lower. Choose a penalty and stopping time using validation evidence. Feature scales affect the meaning of weight magnitudes.

---

name: sec-1-5
part: 1.5 Mathematical Optimization
figure: minimum | Parameter values on the horizontal axis, cost on the vertical
# 1.5 Mathematical optimization

**Mathematical optimization** provides methods for finding parameters that minimize an objective function.

$$\mathbf w^\star\in\arg\min_{\mathbf w}J(\mathbf w)$$

A point in parameter space specifies a model in data space. We will trace the connection for regression and classification.

???

A loss function measures the discrepancy between a prediction and its target. Averaging losses over the training set and adding a penalty when appropriate gives an objective to minimize.

The minimum is a function value. The set $\arg\min J$ contains the parameter choices that attain it. This notation assumes a minimum exists and allows several solutions.

We can compare values at candidate points or use information about slope and curvature. These choices lead to zeroth-, first- and second-order optimization methods.

---

name: lab
sub: Regression
figure: surface | Synthetic data · Fitted line on the left and MSE surface on the right
# Which line corresponds to a point in parameter space?

<img src="assets/m16.png" alt="Cost surfaces and corresponding regression lines">

<small>MLR Fig. 1.16 · Each parameter pair defines a line.</small>

For $\hat y=ax+b$, vary the slope and intercept. Raising the line by one unit lowers $r=y-\hat y$ by one.

???

The points are $(-1,1),(0,4),(1,4)$. The inputs have mean zero and the targets have mean three. Raising the line by $\delta$ decreases every residual $y_i-\hat y_i$ by $\delta$. The red ring marks the current parameter pair.

$$J=\tfrac13\sum_{i=1}^3(ax_i+b-y_i)^2=\tfrac12+\tfrac23(a-1.5)^2+(b-3)^2.$$

**Check by hand.** The cross term vanishes because $\sum x_i=0$. Completing both squares gives the expression above. The initial point $(0,3)$ gives $J=2$. At $(1.5,3)$ both squares vanish and $J=0.5$. The textbook surfaces are schematic. The linked plots use the three stated observations.

Chapters 2 and 5 use prediction error $e=\hat y-y=-r$. Both signs give the same mean squared error (MSE), $J=\sum_i e_i^2/n$. At $(0,3)$ the first error is $+2$, the first residual here is $-2$.

---

name: opt-class
sub: Classification
figure: m17 | MLR Fig. 1.17 · Lower cost on the left and higher cost on the right
# Classification: How does the boundary affect cost?

Each line below corresponds to a parameter choice above. Moving the line can change the predicted labels.

A classification loss can also use the sign and magnitude of a score.

**Optimization** compares objective values. **Generalization** requires evidence from unseen data.

> Could the smooth surface represent the number of mistakes? What does minimizing training cost guarantee?

???

A count of classification errors stays constant until a boundary crosses an observation. The count can then jump. The smooth surface is a conceptual illustration. The book does not specify a loss for this figure.

For labels $y\in\{-1,+1\}$ and score $s$, one possible loss is $\log(1+\exp(-ys))$. A large positive $ys$ gives a small loss. The signed score is generally different from a geometric distance. Chapter 6 develops this idea.

Attaining the minimum gives the best value of the specified training objective within the chosen family. Performance on new data remains an empirical question.

---

name: sec-1-6
part: 1.6 Conclusion
figure: cycle | Use errors on unseen data to revisit representation and model choice.
# 1.6 Conclusion

**Represent.** Extract features and identify available labels.

**Define the task.** Choose regression, classification, dimensionality reduction or clustering.

**Train.** Specify a loss and optimize the parameters.

**Evaluate.** Select on validation data and assess the final model on test data.

> How could one set of shuttle records support three learning tasks? How would you evaluate future trips?

???

**The terrier revisited.** One line classified all 12 training images correctly and missed one of six validation images. Check breed coverage and the information in the features. Repeatedly adjusting a boundary to fix one error can leave future performance unchanged or worse.

**Transfer.** Given departure times, traffic and actual arrival times, predict journey duration by regression, classify late arrivals, or cluster trips by traffic and time of day. For future trips hold out later records and use only information available at departure.

**Next chapter.** How can we improve parameters when we can only query objective values? Chapter 2 introduces zeroth-order optimization.

In the bus example, hold the records fixed. Changing the target changes the task. In the next three chapters, hold the objective fixed and change the information available to the optimizer.
