"""The synthetic bilingual course corpus that ships with Mishkat.

The repository must be demo-able and *evaluable* without anyone's private course
files, so this module holds a small but genuine machine-learning course written in
both English and Arabic. The Arabic is written as Arabic — it is not a translation of
the English lectures, and it covers different sub-topics — because a corpus where every
Arabic passage has an English twin would let a retriever cheat its way through the
bilingual evaluation.

Every claim here is specific and checkable (numbers, formulae, named methods) so the
golden question set in ``evals/datasets/`` can be generated from the text and then
verified against it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

COURSE_EN = "CS-401 · Machine Learning"
COURSE_AR = "حاسب-401 · تعلّم الآلة"


@dataclass(frozen=True)
class Section:
    """One heading plus its prose and bullet points."""

    heading: str
    paragraphs: tuple[str, ...]
    bullets: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class Lecture:
    """A whole lecture: the unit rendered into a PDF, PPTX, DOCX or Markdown file."""

    slug: str
    title: str
    subtitle: str
    course: str
    language: str
    lecturer: str
    sections: tuple[Section, ...]

    @property
    def is_arabic(self) -> bool:
        return self.language == "ar"


# ============================================================== English lectures

INTRO_ML_EN = Lecture(
    slug="01_intro_to_machine_learning",
    title="Introduction to Machine Learning",
    subtitle="Lecture 1 — what learning from data actually means",
    course=COURSE_EN,
    language="en",
    lecturer="Dr. L. Haddad",
    sections=(
        Section(
            heading="What is machine learning?",
            paragraphs=(
                "Tom Mitchell's 1997 definition is still the most useful one: a computer "
                "program is said to learn from experience E with respect to some class of "
                "tasks T and performance measure P, if its performance at tasks in T, as "
                "measured by P, improves with experience E. The definition is worth taking "
                "literally, because it forces you to name all three parts before you write "
                "any code. A spam filter whose task T is classifying email, whose measure P "
                "is the false-positive rate, and whose experience E is a labelled inbox is a "
                "very different system from one that optimises raw accuracy.",
                "Machine learning is useful exactly when a rule is easier to demonstrate "
                "than to state. Nobody can write down the pixel-level rules that distinguish "
                "a cat from a dog, but almost anyone can label a thousand photographs. The "
                "cost of the problem shifts from expertise to data collection.",
            ),
            bullets=(
                "Task T — what the system does.",
                "Performance measure P — how you will know it worked.",
                "Experience E — the data it learns from.",
            ),
        ),
        Section(
            heading="The three learning paradigms",
            paragraphs=(
                "Supervised learning works from labelled examples: each input x arrives with "
                "the desired output y, and the model learns the mapping. Classification "
                "predicts a discrete label, regression predicts a continuous value.",
                "Unsupervised learning has no labels at all. The model looks for structure: "
                "k-means partitions the data into k clusters, principal component analysis "
                "finds the directions of greatest variance, and autoencoders learn a "
                "compressed representation by reconstructing their own input.",
                "Reinforcement learning has neither labels nor a fixed dataset. An agent "
                "takes actions in an environment and receives a scalar reward, and it must "
                "discover a policy that maximises the expected cumulative discounted reward. "
                "The discount factor gamma, usually between 0.9 and 0.99, controls how much "
                "the agent values future reward against immediate reward.",
            ),
        ),
        Section(
            heading="Splitting the data",
            paragraphs=(
                "A model must never be evaluated on data it was fitted to. The standard "
                "practice is a three-way split: roughly 70% of the data for training, 15% "
                "for validation and 15% for the test set. The training set fits the "
                "parameters, the validation set chooses the hyperparameters, and the test "
                "set is touched exactly once, at the very end.",
                "When data is scarce, k-fold cross-validation reuses it more efficiently. "
                "The data is divided into k folds, usually k = 5 or k = 10; the model is "
                "trained k times, each time holding out one fold for validation, and the k "
                "scores are averaged. Cross-validation gives a lower-variance estimate of "
                "generalisation error at the cost of k times the compute.",
                "The single most common way to get a misleadingly good result is data "
                "leakage: computing a normalisation statistic, imputing a missing value or "
                "selecting a feature using the whole dataset before the split. Every such "
                "step must be fitted on the training fold alone.",
            ),
        ),
        Section(
            heading="Bias, variance and overfitting",
            paragraphs=(
                "Expected prediction error decomposes into three terms: squared bias, "
                "variance and irreducible noise. Bias is the error from wrong assumptions — "
                "fitting a straight line to a curve. Variance is the error from sensitivity "
                "to the particular training sample. Irreducible noise is the floor that no "
                "model can go below.",
                "A model with high bias underfits: it performs poorly on both the training "
                "and the validation set. A model with high variance overfits: training error "
                "keeps falling while validation error turns upward. The gap between the two "
                "curves is the diagnostic, not either curve on its own.",
            ),
            bullets=(
                "High bias, low variance — underfitting; the fix is a richer model.",
                "Low bias, high variance — overfitting; the fix is more data or regularisation.",
                "Irreducible noise sets the floor; no model beats it.",
            ),
        ),
        Section(
            heading="Regularisation",
            paragraphs=(
                "Regularisation adds a penalty on model complexity to the loss. L2 "
                "regularisation, also called ridge or weight decay, adds lambda times the "
                "sum of the squared weights; it shrinks every weight smoothly toward zero "
                "but rarely to exactly zero. L1 regularisation, or lasso, adds lambda times "
                "the sum of the absolute weights and drives many of them to exactly zero, "
                "which makes it a feature-selection method as well as a regulariser.",
                "Dropout is the neural-network-specific counterpart. During training each "
                "unit is dropped independently with probability p, commonly p = 0.5 in fully "
                "connected layers and p = 0.1 to 0.2 in convolutional ones. At test time no "
                "units are dropped and the activations are scaled accordingly, which makes "
                "the network behave like an ensemble of exponentially many thinned networks.",
                "Early stopping is the cheapest regulariser of all: monitor validation loss "
                "and stop when it has not improved for a fixed number of epochs, called the "
                "patience, then restore the best checkpoint.",
            ),
        ),
    ),
)

LINEAR_MODELS_EN = Lecture(
    slug="02_linear_models_and_optimisation",
    title="Linear Models and Gradient Descent",
    subtitle="Lecture 2 — the optimisation machinery everything else inherits",
    course=COURSE_EN,
    language="en",
    lecturer="Dr. L. Haddad",
    sections=(
        Section(
            heading="Linear regression",
            paragraphs=(
                "Linear regression predicts y as w transpose x plus b. It is fitted by "
                "minimising the mean squared error, the average of the squared differences "
                "between prediction and target. Squaring makes the loss differentiable "
                "everywhere and penalises large errors quadratically, which is also why it "
                "is sensitive to outliers.",
                "The closed-form solution, the normal equation, is w equals the inverse of X "
                "transpose X, times X transpose y. It is exact but costs O(d cubed) to invert "
                "a d by d matrix, so it stops being practical somewhere around ten thousand "
                "features. Above that, iterative optimisation wins.",
            ),
        ),
        Section(
            heading="Gradient descent",
            paragraphs=(
                "Gradient descent updates the parameters in the direction of steepest "
                "descent: theta becomes theta minus alpha times the gradient of the loss "
                "with respect to theta. The learning rate alpha is the single most important "
                "hyperparameter in the whole procedure. Too small and training crawls; too "
                "large and the loss oscillates or diverges outright.",
                "Batch gradient descent uses the entire training set for each update, which "
                "is stable but slow. Stochastic gradient descent uses one example at a time, "
                "which is fast and noisy. Mini-batch gradient descent is the compromise used "
                "in practice, with batch sizes typically between 32 and 256 — large enough "
                "to use the hardware efficiently, small enough that the gradient noise still "
                "helps escape sharp minima.",
            ),
            bullets=(
                "Batch — exact gradient, one update per epoch.",
                "Stochastic — one example per update, very noisy.",
                "Mini-batch — 32 to 256 examples; the practical default.",
            ),
        ),
        Section(
            heading="Momentum and Adam",
            paragraphs=(
                "Momentum accumulates an exponentially decaying average of past gradients "
                "and steps along that instead, which damps oscillation across a ravine and "
                "accelerates progress along it. The momentum coefficient beta is almost "
                "always 0.9.",
                "Adam combines momentum with a per-parameter adaptive learning rate. It "
                "keeps a first-moment estimate with decay beta-1 = 0.9 and a second-moment "
                "estimate with decay beta-2 = 0.999, applies a bias correction to both, and "
                "divides the step by the square root of the second moment plus epsilon, "
                "where epsilon is 1e-8 for numerical stability. Its default learning rate is "
                "0.001, which is why so much published code never tunes it.",
            ),
        ),
        Section(
            heading="Logistic regression",
            paragraphs=(
                "For binary classification, logistic regression passes the linear score "
                "through the sigmoid function, one over one plus e to the minus z, which "
                "maps any real number into the interval zero to one and is read as a "
                "probability. The decision threshold is 0.5 by default, but it should be "
                "moved whenever the two kinds of error have different costs.",
                "The loss is binary cross-entropy, the negative log-likelihood of the "
                "labels. Unlike mean squared error it is convex in the parameters for a "
                "linear model, so gradient descent converges to the global optimum. For more "
                "than two classes, softmax replaces sigmoid and categorical cross-entropy "
                "replaces the binary form.",
            ),
        ),
        Section(
            heading="Feature scaling",
            paragraphs=(
                "Gradient descent converges far faster when features share a scale. "
                "Standardisation subtracts the mean and divides by the standard deviation, "
                "producing features with mean 0 and variance 1. Min-max normalisation maps "
                "each feature linearly onto the interval zero to one instead, which is the "
                "right choice when a bounded range matters more than the shape of the "
                "distribution.",
                "The scaler's parameters must be estimated on the training set and then "
                "applied unchanged to validation and test data. Fitting the scaler on all "
                "the data is the textbook example of leakage.",
            ),
        ),
    ),
)

NEURAL_NETWORKS_EN = Lecture(
    slug="03_neural_networks",
    title="Neural Networks and Backpropagation",
    subtitle="Lecture 3 — depth, activations and the chain rule",
    course=COURSE_EN,
    language="en",
    lecturer="Dr. N. Farouk",
    sections=(
        Section(
            heading="From perceptron to multilayer network",
            paragraphs=(
                "A single perceptron computes a weighted sum and applies a threshold. "
                "Minsky and Papert showed in 1969 that it cannot represent XOR, because XOR "
                "is not linearly separable. Stacking layers with a non-linear activation "
                "between them removes that limitation.",
                "The universal approximation theorem says a feedforward network with a "
                "single hidden layer and enough units can approximate any continuous "
                "function on a compact domain to arbitrary accuracy. It says nothing about "
                "how many units that takes, or whether gradient descent will find them — "
                "which is precisely why depth, rather than width, is what practitioners buy.",
            ),
        ),
        Section(
            heading="Activation functions",
            paragraphs=(
                "ReLU, the maximum of zero and x, is the default hidden activation. It costs "
                "one comparison, does not saturate for positive inputs, and gives a gradient "
                "of exactly 1 there. Its failure mode is the dying ReLU: a unit whose input "
                "is always negative outputs zero forever and receives no gradient.",
                "Sigmoid saturates at both ends with a maximum derivative of 0.25, so "
                "gradients shrink by at least a factor of four per layer — the original "
                "vanishing-gradient problem. Tanh is zero-centred and saturates at plus and "
                "minus one, with a maximum derivative of 1, which makes it strictly better "
                "than sigmoid for hidden layers. GELU, which weights the input by the "
                "standard normal cumulative distribution function, is the activation used "
                "throughout modern transformer models.",
            ),
            bullets=(
                "ReLU — max(0, x); the default; can die.",
                "Leaky ReLU — small negative slope, commonly 0.01; does not die.",
                "Sigmoid — output in (0,1); only for the output layer of a binary classifier.",
                "Tanh — output in (-1,1); zero-centred.",
                "GELU — smooth; the transformer default.",
            ),
        ),
        Section(
            heading="Backpropagation",
            paragraphs=(
                "Backpropagation is the chain rule applied with dynamic programming. The "
                "forward pass computes and caches each layer's activations; the backward "
                "pass propagates the derivative of the loss from the output back to every "
                "parameter, reusing the cached values. Its cost is roughly twice that of the "
                "forward pass, and its memory cost is proportional to the depth, because "
                "every intermediate activation must be kept.",
                "Vanishing and exploding gradients are the two failure modes of deep "
                "backpropagation. Multiplying many derivatives smaller than one drives the "
                "signal to zero; multiplying many larger than one blows it up. Gradient "
                "clipping caps the global gradient norm — a threshold of 1.0 is a common "
                "default — and residual connections give the gradient a path that skips "
                "layers entirely.",
            ),
        ),
        Section(
            heading="Initialisation and normalisation",
            paragraphs=(
                "Initialising every weight to zero makes all units in a layer identical and "
                "they stay identical forever. Xavier (Glorot) initialisation draws weights "
                "with variance 2 divided by fan-in plus fan-out and suits tanh; He "
                "initialisation uses variance 2 divided by fan-in and is the right choice for "
                "ReLU, because ReLU discards half the distribution.",
                "Batch normalisation standardises each feature across the mini-batch and "
                "then applies a learned scale and shift. It allows much higher learning "
                "rates and acts as a mild regulariser, but it couples the examples in a "
                "batch, which makes it awkward for very small batches and for recurrent "
                "models. Layer normalisation standardises across the features of a single "
                "example instead, which is why transformers use it.",
            ),
        ),
        Section(
            heading="Convolutional and recurrent layers",
            paragraphs=(
                "A convolutional layer applies the same small kernel across the whole input, "
                "which gives it translation equivariance and cuts the parameter count "
                "dramatically: a 3 by 3 kernel over C input channels and F output channels "
                "has 9 times C times F weights regardless of the image size. Pooling then "
                "reduces spatial resolution and widens the receptive field.",
                "Recurrent networks process a sequence one step at a time and carry a hidden "
                "state forward. Plain RNNs struggle to learn dependencies longer than about "
                "ten steps; LSTM and GRU cells add multiplicative gates that let the cell "
                "state pass through unchanged, which is what makes long-range credit "
                "assignment possible. Their sequential nature is also their weakness, since "
                "the time steps cannot be parallelised.",
            ),
        ),
    ),
)

TRANSFORMERS_EN = Lecture(
    slug="04_transformers_and_attention",
    title="Transformers and the Attention Mechanism",
    subtitle="Lecture 4 — why attention replaced recurrence",
    course=COURSE_EN,
    language="en",
    lecturer="Dr. N. Farouk",
    sections=(
        Section(
            heading="Scaled dot-product attention",
            paragraphs=(
                "Attention maps a query and a set of key-value pairs to a weighted sum of "
                "the values. Scaled dot-product attention computes the softmax of Q times K "
                "transpose divided by the square root of d_k, and multiplies the result by V. "
                "The division by the square root of d_k is not cosmetic: without it the dot "
                "products grow with dimension, the softmax saturates, and the gradient "
                "vanishes.",
                "Self-attention is the case where queries, keys and values all come from the "
                "same sequence, so every position can attend to every other position in a "
                "single operation. The path length between any two tokens is therefore "
                "constant, whereas a recurrent network needs a number of steps proportional "
                "to their distance.",
            ),
        ),
        Section(
            heading="Multi-head attention",
            paragraphs=(
                "Instead of one attention function over d_model dimensions, the transformer "
                "runs h attention heads in parallel over d_model divided by h dimensions "
                "each, then concatenates and projects the results. The base model uses h = 8 "
                "heads with d_model = 512, giving 64 dimensions per head. Different heads "
                "learn different relations — syntactic dependency, coreference, positional "
                "offset — which a single averaged head would blur together.",
            ),
        ),
        Section(
            heading="Positional encoding",
            paragraphs=(
                "Attention is permutation-equivariant, so without positional information a "
                "transformer cannot tell one word order from another. The original model "
                "adds fixed sinusoidal encodings, using sine for even dimensions and cosine "
                "for odd ones with geometrically increasing wavelengths, which lets the "
                "model attend by relative offset and extrapolate beyond training lengths. "
                "Learned absolute embeddings and rotary position embeddings are the common "
                "modern alternatives.",
            ),
        ),
        Section(
            heading="The full architecture",
            paragraphs=(
                "The architecture introduced in 'Attention Is All You Need' in 2017 has an "
                "encoder and a decoder of six identical layers each. Every layer contains a "
                "multi-head attention sublayer and a position-wise feedforward network of "
                "inner dimension 2048, each wrapped in a residual connection followed by "
                "layer normalisation. The decoder adds a masked self-attention sublayer so "
                "that a position can never attend to a later one.",
                "The dominant cost is the attention matrix itself, which is quadratic in the "
                "sequence length: O(n squared times d) time and O(n squared) memory. That "
                "quadratic term is the reason context windows were historically short, and "
                "the target of every efficient-attention variant since, from sparse and "
                "linear attention to FlashAttention's IO-aware exact computation.",
            ),
            bullets=(
                "Encoder and decoder: 6 layers each.",
                "d_model = 512, feedforward inner dimension = 2048, h = 8 heads.",
                "Attention cost: O(n²·d) time, O(n²) memory.",
                "Residual connection plus layer normalisation around every sublayer.",
            ),
        ),
    ),
)

EVALUATION_EN = Lecture(
    slug="05_evaluation_metrics",
    title="Evaluating Models and Retrieval Systems",
    subtitle="Lecture 5 — measuring the thing you actually care about",
    course=COURSE_EN,
    language="en",
    lecturer="Dr. L. Haddad",
    sections=(
        Section(
            heading="The confusion matrix",
            paragraphs=(
                "Every binary classification result is one of four cells: true positive, "
                "false positive, true negative, false negative. Accuracy is the proportion "
                "of correct predictions, and it is actively misleading on imbalanced data — "
                "a detector that always predicts 'healthy' scores 99% accuracy on a disease "
                "with 1% prevalence while catching nothing.",
                "Precision is true positives divided by all predicted positives: of the "
                "cases you flagged, how many were right. Recall is true positives divided by "
                "all actual positives: of the cases that existed, how many you caught. The "
                "F1 score is their harmonic mean, which is low unless both are high.",
            ),
            bullets=(
                "Precision = TP / (TP + FP).",
                "Recall = TP / (TP + FN).",
                "F1 = 2 · precision · recall / (precision + recall).",
            ),
        ),
        Section(
            heading="Threshold-free metrics",
            paragraphs=(
                "ROC-AUC plots the true-positive rate against the false-positive rate across "
                "every threshold and reports the area underneath. It equals the probability "
                "that a randomly chosen positive scores above a randomly chosen negative; "
                "0.5 is chance and 1.0 is perfect. On heavily imbalanced data it flatters a "
                "model, because the false-positive rate has a huge denominator.",
                "The precision-recall curve and its area are the honest alternative when "
                "positives are rare, since both axes ignore the true negatives that dominate "
                "the data.",
            ),
        ),
        Section(
            heading="Retrieval metrics",
            paragraphs=(
                "Retrieval is evaluated on ranked lists, so position matters. Recall@k is "
                "the fraction of queries whose relevant document appears in the top k. Mean "
                "reciprocal rank averages one divided by the rank of the first relevant "
                "result, so a hit at rank 1 scores 1.0, at rank 2 scores 0.5, and at rank 4 "
                "scores 0.25.",
                "Normalised discounted cumulative gain is the standard when relevance is "
                "graded rather than binary. Discounted cumulative gain sums each result's "
                "gain divided by the logarithm base two of one plus its rank, and nDCG "
                "divides that by the score of the ideal ranking, producing a number between "
                "0 and 1 that is comparable across queries with different numbers of "
                "relevant documents.",
            ),
        ),
        Section(
            heading="Evaluating generated answers",
            paragraphs=(
                "For a retrieval-augmented system, retrieval quality and answer quality must "
                "be measured separately, because a fluent answer built on the wrong passage "
                "is worse than no answer. Groundedness asks whether every claim in the answer "
                "is supported by the retrieved context. Citation precision asks whether the "
                "spans the answer points at are the ones it actually used.",
                "Refusal accuracy is the third axis and the one most often skipped: over a "
                "set of questions the corpus genuinely cannot answer, how often does the "
                "system decline instead of inventing something? A system that never refuses "
                "has not solved hallucination, it has hidden it.",
            ),
        ),
    ),
)

# =============================================================== Arabic lectures

INTRO_ML_AR = Lecture(
    slug="06_muqaddima_fi_taallum_alaala",
    title="مقدّمة في تعلّم الآلة",
    subtitle="المحاضرة الأولى — كيف تتعلّم الحواسيب من البيانات",
    course=COURSE_AR,
    language="ar",
    lecturer="د. سارة المنصوري",
    sections=(
        Section(
            heading="ما هو تعلّم الآلة؟",
            paragraphs=(
                "تعلّم الآلة فرع من الذكاء الاصطناعي يهدف إلى بناء أنظمة تستنتج القواعد من "
                "الأمثلة بدلاً من أن تُبرمَج بها صراحة. الفكرة الجوهرية أنّ بعض المهام يسهل "
                "عرضها ويصعب وصفها؛ فلا أحد يستطيع كتابة القواعد التي تميّز صورة قطّ عن صورة "
                "كلب، لكنّ أيّ شخص يستطيع تصنيف ألف صورة يدويًا.",
                "تنتقل بذلك كلفة المسألة من الخبرة البرمجية إلى جمع البيانات وتنظيفها، وهذا "
                "التحوّل هو ما يفسّر لماذا صارت جودة البيانات أهمّ من ذكاء الخوارزمية في "
                "معظم التطبيقات العملية.",
            ),
            bullets=(
                "المهمّة: ما الذي يفعله النظام.",
                "مقياس الأداء: كيف نعرف أنّه نجح.",
                "الخبرة: البيانات التي يتعلّم منها.",
            ),
        ),
        Section(
            heading="أنماط التعلّم الثلاثة",
            paragraphs=(
                "التعلّم المُشرَف يعتمد على بيانات موسومة، أي أنّ كلّ مُدخَل يأتي مصحوبًا "
                "بالمخرَج المطلوب. إذا كان المخرَج فئة منفصلة سمّينا المسألة تصنيفًا، وإذا "
                "كان قيمة مستمرّة سمّيناها انحدارًا.",
                "التعلّم غير المُشرَف يعمل على بيانات بلا أوسمة، ويبحث عن بنية كامنة فيها. "
                "خوارزمية المتوسّطات-ك تقسّم البيانات إلى ك عنقودًا، وتحليل المكوّنات الرئيسة "
                "يجد الاتجاهات ذات أكبر تباين ويستعمل لتقليل الأبعاد.",
                "التعلّم المعزَّز لا يملك أوسمة ولا مجموعة بيانات ثابتة، بل وكيل يتّخذ "
                "إجراءات في بيئة ويتلقّى مكافأة عددية، وعليه أن يكتشف سياسة تعظّم المكافأة "
                "التراكمية المتوقَّعة. يتحكّم معامل الخصم — وقيمته عادةً بين 0.9 و0.99 — في "
                "مدى اهتمام الوكيل بالمكافأة المستقبلية مقابل الفورية.",
            ),
        ),
        Section(
            heading="تقسيم البيانات والتحقّق المتقاطع",
            paragraphs=(
                "لا يجوز تقييم النموذج على البيانات نفسها التي دُرِّب عليها. القسمة المعيارية "
                "ثلاثية: نحو 70% للتدريب و15% للتحقّق و15% للاختبار. مجموعة التدريب تضبط "
                "المعاملات، ومجموعة التحقّق تختار المعاملات الفائقة، ومجموعة الاختبار "
                "تُستعمَل مرّة واحدة فقط في النهاية.",
                "عند شحّ البيانات نلجأ إلى التحقّق المتقاطع بطيّات-ك، فنقسّم البيانات إلى ك "
                "طيّة — وغالبًا ك تساوي 5 أو 10 — ونكرّر التدريب ك مرّة، محتفظين في كلّ مرّة "
                "بطيّة واحدة للتحقّق، ثمّ نأخذ متوسّط النتائج. يمنح ذلك تقديرًا أقلّ تباينًا "
                "لخطأ التعميم مقابل كلفة حسابية أكبر بمقدار ك أضعاف.",
                "أخطر ما يفسد التقييم هو تسرّب البيانات، أي حساب أيّ إحصاء — كالمتوسّط "
                "والانحراف المعياري — على كامل البيانات قبل التقسيم. يجب أن تُحسَب هذه "
                "الإحصاءات على بيانات التدريب وحدها ثمّ تُطبَّق كما هي على البقية.",
            ),
        ),
        Section(
            heading="الانحياز والتباين والإفراط في التخصيص",
            paragraphs=(
                "يتحلّل خطأ التنبّؤ المتوقَّع إلى ثلاثة حدود: مربّع الانحياز، والتباين، "
                "والضوضاء غير القابلة للاختزال. الانحياز خطأ ناتج عن افتراضات خاطئة كأن نُلائم "
                "خطًّا مستقيمًا لعلاقة منحنية، والتباين خطأ ناتج عن شدّة حساسية النموذج لعيّنة "
                "التدريب بعينها.",
                "النموذج عالي الانحياز يعاني نقص التخصيص فيسيء الأداء على التدريب والتحقّق "
                "معًا. أمّا النموذج عالي التباين فيُفرِط في التخصيص: يستمرّ خطأ التدريب في "
                "الانخفاض بينما يبدأ خطأ التحقّق في الارتفاع، والفجوة بين المنحنيين هي "
                "العلامة التشخيصية لا أحدهما منفردًا.",
            ),
        ),
        Section(
            heading="التسوية ووسائل كبح التعقيد",
            paragraphs=(
                "التسوية تضيف عقوبة على تعقيد النموذج إلى دالّة الخسارة. تسوية ل2 المعروفة "
                "بالانحدار الحِيدي تضيف لامدا مضروبة في مجموع مربّعات الأوزان فتقلّصها جميعًا "
                "نحو الصفر دون أن تصل إليه غالبًا، بينما تضيف تسوية ل1 مجموع القيم المطلقة "
                "للأوزان فتدفع كثيرًا منها إلى الصفر تمامًا، ولذلك تصلح لانتقاء السمات أيضًا.",
                "أمّا الإسقاط العشوائي فخاصّ بالشبكات العصبية: تُعطَّل كلّ وحدة أثناء التدريب "
                "باحتمال ثابت، وقيمته الشائعة 0.5 في الطبقات المتّصلة بالكامل، ولا يُعطَّل شيء "
                "أثناء الاختبار. يجعل ذلك الشبكة تتصرّف كتجميعة لعدد هائل من الشبكات المخفّفة.",
                "والإيقاف المبكر أرخص وسائل التسوية جميعًا: نراقب خسارة التحقّق ونتوقّف إذا لم "
                "تتحسّن خلال عدد محدّد من الحِقَب يسمّى الصبر، ثمّ نعود إلى أفضل نسخة محفوظة.",
            ),
        ),
    ),
)

NEURAL_NETWORKS_AR = Lecture(
    slug="07_alshabakat_alasabiya",
    title="الشبكات العصبية والانتشار العكسي",
    subtitle="المحاضرة الثانية — العمق ودوالّ التنشيط وقاعدة السلسلة",
    course=COURSE_AR,
    language="ar",
    lecturer="د. سارة المنصوري",
    sections=(
        Section(
            heading="من المُدرِك إلى الشبكة متعدّدة الطبقات",
            paragraphs=(
                "يحسب المُدرِك المفرد مجموعًا موزونًا للمدخلات ثمّ يطبّق عتبة. أثبت مينسكي "
                "وبابرت سنة 1969 أنّه عاجز عن تمثيل دالّة أو-الحصرية لأنّها غير قابلة للفصل "
                "خطّيًا، وقد أزال تكديسُ الطبقات مع دالّة تنشيط غير خطّية بينها هذا القيد.",
                "تنصّ مبرهنة التقريب الشامل على أنّ شبكة تغذية أمامية بطبقة خفيّة واحدة وعدد "
                "كافٍ من الوحدات تستطيع تقريب أيّ دالّة مستمرّة على مجال مضغوط بأيّ دقّة "
                "مطلوبة. لكنّها لا تقول كم وحدة يلزم ولا إن كان الانحدار التدرّجي سيعثر "
                "عليها، ولهذا يشتري الممارسون العمق لا العرض.",
            ),
        ),
        Section(
            heading="دوالّ التنشيط",
            paragraphs=(
                "دالّة الوحدة الخطّية المقوّمة، وهي أكبر القيمتين صفر و س، هي الخيار الافتراضي "
                "في الطبقات الخفيّة لأنّها رخيصة حسابيًّا ولا تتشبّع للمدخلات الموجبة ويكون "
                "اشتقاقها هناك مساويًا للواحد. عيبها المعروف هو موت الوحدة: إذا صار دخلها "
                "سالبًا دائمًا أخرجت صفرًا إلى الأبد ولم تتلقَّ أيّ تدرّج.",
                "تتشبّع الدالّة السينية عند طرفيها وأقصى اشتقاق لها 0.25، أي أنّ التدرّج ينكمش "
                "أربع مرّات على الأقلّ في كلّ طبقة، وهذه هي مشكلة تلاشي التدرّج الأصلية. أمّا "
                "دالّة الظلّ الزائدي فمتمركزة حول الصفر وأقصى اشتقاق لها الواحد، ولذلك تتفوّق "
                "على السينية في الطبقات الخفيّة. وتستعمل النماذج الحديثة دالّة جيلو التي تزن "
                "المدخل بدالّة التوزيع التراكمي الطبيعي.",
            ),
            bullets=(
                "الوحدة الخطّية المقوّمة: الخيار الافتراضي، وقد تموت وحداتها.",
                "الوحدة المقوّمة المتسرّبة: ميل سالب صغير قدره 0.01، فلا تموت.",
                "السينية: مخرجها بين صفر وواحد، وتُستعمَل في طبقة الخرج فقط.",
                "الظلّ الزائدي: مخرجه بين سالب واحد وواحد، ومتمركز حول الصفر.",
            ),
        ),
        Section(
            heading="الانتشار العكسي",
            paragraphs=(
                "الانتشار العكسي ليس إلّا قاعدة السلسلة مطبَّقة بأسلوب البرمجة الديناميكية. "
                "يحسب المرور الأمامي تنشيطات كلّ طبقة ويخزّنها، ثمّ ينشر المرور العكسي مشتقّة "
                "الخسارة من الخرج إلى كلّ معامل مستعينًا بالقيم المخزَّنة. كلفته الزمنية نحو "
                "ضعف كلفة المرور الأمامي، وكلفته في الذاكرة تتناسب مع العمق لأنّ كلّ تنشيط "
                "وسيط يجب الاحتفاظ به.",
                "لتلاشي التدرّج وانفجاره وجهان لمشكلة واحدة: ضرب مشتقّات أصغر من الواحد مرارًا "
                "يقود الإشارة إلى الصفر، وضرب مشتقّات أكبر من الواحد يفجّرها. يعالَج الانفجار "
                "بقصّ التدرّج عند عتبة للمعيار الكلّي قيمتها الشائعة 1.0، ويعالَج التلاشي "
                "بالوصلات المتبقّية التي تمنح التدرّج مسارًا يتجاوز الطبقات.",
            ),
        ),
        Section(
            heading="التهيئة والتوحيد",
            paragraphs=(
                "تهيئة كلّ الأوزان بالصفر تجعل وحدات الطبقة الواحدة متطابقة وتبقى متطابقة إلى "
                "الأبد، ولذلك تُهيَّأ الأوزان عشوائيًّا بتباين محسوب. تهيئة إكسافييه تناسب "
                "دالّة الظلّ الزائدي وتستعمل تباينًا مقداره اثنان مقسومًا على مجموع عدد "
                "المدخلات والمخرجات، بينما تناسب تهيئة هي دالّةَ الوحدة المقوّمة وتستعمل "
                "اثنين مقسومًا على عدد المدخلات وحده لأنّ الدالّة تهمل نصف التوزيع.",
                "يوحّد التوحيد الدُّفعي كلّ سمة عبر أمثلة الدفعة ثمّ يطبّق قياسًا وإزاحة "
                "متعلَّمين، فيسمح بمعدّلات تعلّم أعلى ويعمل كمُسوٍّ خفيف، لكنّه يربط أمثلة "
                "الدفعة ببعضها فيصعب استعماله مع الدفعات الصغيرة. أمّا التوحيد الطبقي فيوحّد "
                "عبر سمات المثال الواحد، ولهذا تعتمده المحوّلات.",
            ),
        ),
    ),
)

TRANSFORMERS_AR = Lecture(
    slug="08_almuhawwilat_wa_aliyat_alintibah",
    title="المحوّلات وآليّة الانتباه",
    subtitle="المحاضرة الثالثة — لماذا حلّ الانتباه محلّ التكرار",
    course=COURSE_AR,
    language="ar",
    lecturer="د. سارة المنصوري",
    sections=(
        Section(
            heading="الانتباه بالجداء القياسي المقيس",
            paragraphs=(
                "يحوّل الانتباه استعلامًا ومجموعةً من أزواج المفتاح والقيمة إلى مجموع موزون "
                "للقيم. يحسب الانتباه بالجداء القياسي المقيس دالّةَ سوفت-ماكس لحاصل ضرب "
                "مصفوفة الاستعلامات في منقول مصفوفة المفاتيح مقسومًا على الجذر التربيعي لبعد "
                "المفتاح، ثمّ يضرب الناتج في مصفوفة القيم.",
                "القسمة على جذر بعد المفتاح ليست تجميلية: من دونها تكبر الجداءات القياسية مع "
                "ازدياد البعد فتتشبّع دالّة سوفت-ماكس ويتلاشى التدرّج. وحين تأتي الاستعلامات "
                "والمفاتيح والقيم من التسلسل نفسه سمّينا العملية انتباهًا ذاتيًّا، وعندها "
                "يستطيع كلّ موضع الانتباه إلى كلّ موضع آخر في خطوة واحدة، فيبقى طول المسار "
                "بين أيّ رمزين ثابتًا خلافًا للشبكات التكرارية.",
            ),
        ),
        Section(
            heading="الانتباه متعدّد الرؤوس",
            paragraphs=(
                "بدلًا من دالّة انتباه واحدة على كامل بُعد النموذج، يشغّل المحوّل عدّة رؤوس "
                "انتباه على التوازي، كلّ رأس على بُعد النموذج مقسومًا على عدد الرؤوس، ثمّ "
                "يوصل النواتج ويسقطها إسقاطًا خطّيًّا. يستعمل النموذج الأساس ثمانية رؤوس مع "
                "بُعد نموذج قدره 512، أي 64 بُعدًا لكلّ رأس.",
                "تتعلّم الرؤوس المختلفة علاقات مختلفة: بعضها يتتبّع التبعية النحوية، وبعضها "
                "الإحالة المرجعية، وبعضها الإزاحة الموضعية. رأس واحد يحسب متوسّطًا لكلّ ذلك "
                "كان سيطمس هذه الفروق.",
            ),
        ),
        Section(
            heading="الترميز الموضعي",
            paragraphs=(
                "الانتباه متكافئ تحت التبديل، أي أنّه لا يميّز ترتيب الكلمات من تلقاء نفسه، "
                "ولذلك لا بدّ من حقن معلومة الموضع. يضيف النموذج الأصلي ترميزًا جيبيًّا ثابتًا "
                "يستعمل دالّة الجيب للأبعاد الزوجية وجيب التمام للأبعاد الفردية بأطوال موجية "
                "متزايدة هندسيًّا، ممّا يتيح للنموذج الانتباه بالإزاحة النسبية والتعميم على "
                "تسلسلات أطول من تلك التي دُرِّب عليها.",
                "البديلان الشائعان اليوم هما التضمينات الموضعية المطلقة المتعلَّمة، والتضمينات "
                "الموضعية الدورانية التي تدوّر متّجهي الاستعلام والمفتاح بزاوية تتناسب مع "
                "الموضع فتُشفَّر الإزاحة النسبية في الجداء القياسي مباشرةً.",
            ),
        ),
        Section(
            heading="البنية الكاملة وكلفتها",
            paragraphs=(
                "قدّمت ورقة «الانتباه هو كلّ ما تحتاج» سنة 2017 بنية من مُرمِّز ومُفكِّك، كلّ "
                "منهما ستّ طبقات متطابقة. تحتوي كلّ طبقة على طبقة فرعية للانتباه متعدّد "
                "الرؤوس وأخرى للتغذية الأمامية الموضعية ببُعد داخلي قدره 2048، وتحيط بكلّ "
                "منهما وصلة متبقّية يتبعها توحيد طبقي. ويضيف المُفكِّك طبقة انتباه ذاتي "
                "مقنَّعة تمنع أيّ موضع من الانتباه إلى ما يليه.",
                "الكلفة المهيمنة هي مصفوفة الانتباه نفسها، وهي تربيعية في طول التسلسل: زمنها "
                "من رتبة مربّع الطول مضروبًا في البعد، وذاكرتها من رتبة مربّع الطول. هذا الحدّ "
                "التربيعي هو سبب قِصَر نوافذ السياق تاريخيًّا، وهو هدف كلّ بديل كفء للانتباه "
                "منذ ذلك الحين، من الانتباه المتناثر والخطّي إلى فلاش-أتنشن التي تحسب النتيجة "
                "نفسها بالضبط لكن بوعي بحركة الذاكرة.",
            ),
            bullets=(
                "المُرمِّز والمُفكِّك: ستّ طبقات لكلّ منهما.",
                "بُعد النموذج 512، والبُعد الداخلي للتغذية الأمامية 2048، وعدد الرؤوس ثمانية.",
                "كلفة الانتباه: مربّع الطول في البعد زمنًا، ومربّع الطول ذاكرةً.",
                "وصلة متبقّية وتوحيد طبقي حول كلّ طبقة فرعية.",
            ),
        ),
    ),
)

ARABIC_NLP_AR = Lecture(
    slug="09_muaalajat_allugha_alarabiya",
    title="معالجة اللغة العربية الطبيعية",
    subtitle="المحاضرة الرابعة — لماذا تحتاج العربية معالجة خاصّة",
    course=COURSE_AR,
    language="ar",
    lecturer="د. سارة المنصوري",
    sections=(
        Section(
            heading="التطبيع الإملائي",
            paragraphs=(
                "تكتب العربية الكلمة الواحدة بأشكال إملائية متعدّدة، فألف الهمزة قد تُرسَم "
                "همزةً على الألف أو تحتها أو ألفًا مجرّدة، والتاء المربوطة تُكتَب أحيانًا هاءً، "
                "والألف المقصورة تلتبس بالياء. لذلك يبدأ أيّ خطّ معالجة عربي بتطبيع هذه "
                "الأشكال إلى صورة قياسية واحدة قبل الفهرسة أو المطابقة.",
                "يشمل التطبيع كذلك حذف التشكيل وحذف التطويل ورد الأرقام العربية-الهندية إلى "
                "نظيرتها اللاتينية. القاعدة الذهبية أنّ التطبيع للمطابقة لا للعرض: يُحتفَظ "
                "بالنصّ الأصلي كما هو لعرضه على القارئ، ويُخزَّن الشكل المطبَّع بجانبه للبحث "
                "فقط، وإلّا ضاع التشكيل الذي قد يكون ضروريًّا لفهم الكلمة.",
            ),
            bullets=(
                "ردّ صور الألف جميعها إلى ألف مجرّدة.",
                "ردّ التاء المربوطة إلى هاء، والألف المقصورة إلى ياء.",
                "حذف التشكيل والتطويل.",
                "ردّ الأرقام العربية-الهندية إلى الأرقام اللاتينية.",
            ),
        ),
        Section(
            heading="الصرف والتجزيء",
            paragraphs=(
                "العربية لغة اشتقاقية غنيّة صرفيًّا: تُبنى الكلمة من جذر ثلاثي أو رباعي على "
                "وزن، وتلتصق بها سوابق ولواحق تحمل التعريف وحروف الجرّ والضمائر وعلامات "
                "الجمع. الكلمة الواحدة قد تقابل جملة كاملة في الإنجليزية، ولذلك يفشل التجزيء "
                "بالفراغات وحده في كشف الوحدات الدلالية.",
                "يفيد التجزيء بالوحدات الفرعية هنا، إذ تتعلّم خوارزميات مثل ترميز أزواج "
                "البايتات مفردات من مقاطع متكرّرة فتغطّي الاشتقاقات الكثيرة بعدد محدود من "
                "الرموز. غير أنّ ذلك يجعل النصّ العربي يستهلك رموزًا أكثر لكلّ حرف من النصّ "
                "اللاتيني في المفردات متعدّدة اللغات، وهو أمر يجب أخذه في الحسبان عند تقدير "
                "أطوال المقاطع وميزانيات السياق.",
            ),
        ),
        Section(
            heading="الاتّجاه والعرض",
            paragraphs=(
                "تُكتَب العربية من اليمين إلى اليسار، لكنّ النصّ يُخزَّن دائمًا بالترتيب "
                "المنطقي لا البصري، ويتكفّل عارض النصّ بتطبيق خوارزمية الاتّجاه ثنائي "
                "الاتّجاه. الخطأ الشائع هو عكس السلسلة برمجيًّا لجعلها «تبدو صحيحة»، وهو "
                "يفسد البحث والمقارنة ويصعب تداركه لاحقًا.",
                "تظهر المشكلة بوضوح في ملفّات PDF المولَّدة بأدوات قديمة، إذ تخزّن أشكال "
                "الحروف المتّصلة بالترتيب البصري، فيخرج النصّ المستخرَج مشوّهًا. يمكن إصلاح "
                "ذلك آليًّا بردّ الأشكال إلى حروفها الأساسية والاستدلال على الترتيب من موضع "
                "الاتّصال في كلّ شكل.",
            ),
        ),
        Section(
            heading="البحث الهجين في العربية",
            paragraphs=(
                "لا يكفي البحث المعجمي وحده في العربية بسبب تعدّد الاشتقاقات، ولا يكفي البحث "
                "الدلالي وحده لأنّه يخفق في المصطلحات النادرة وأسماء الأعلام والأرقام. الجمع "
                "بينهما بالدمج التبادلي للرتب يعالج نقاط ضعف كلٍّ منهما: يجلب البحث الدلالي "
                "الصياغات المختلفة، ويثبّت البحث المعجمي المطابقات الحرفية الدقيقة.",
                "من المهمّ أن يمرّ الاستعلام والوثيقة بخطّ التطبيع نفسه، وإلّا فشلت المطابقة "
                "المعجمية لأسباب إملائية بحتة لا علاقة لها بالمعنى.",
            ),
        ),
    ),
)

TREES_EN = Lecture(
    slug="12_trees_and_ensembles",
    title="Decision Trees and Ensemble Methods",
    subtitle="Lecture 6 — why averaging many weak models beats tuning one strong one",
    course=COURSE_EN,
    language="en",
    lecturer="Dr. N. Farouk",
    sections=(
        Section(
            heading="Growing a decision tree",
            paragraphs=(
                "A decision tree splits the data recursively, choosing at each node the "
                "feature and threshold that most reduce impurity. For classification, "
                "impurity is measured with Gini impurity or entropy; Gini is marginally "
                "cheaper to compute and the two almost always select the same split. For "
                "regression the criterion is the reduction in variance.",
                "Grown without limit, a tree memorises the training set: it will keep "
                "splitting until every leaf is pure, which means every leaf holds one "
                "example. The controls are maximum depth, minimum samples per leaf and "
                "minimum impurity decrease, and beyond them cost-complexity pruning, which "
                "removes the subtrees whose contribution does not justify their size.",
            ),
            bullets=(
                "Gini impurity — 1 minus the sum of squared class probabilities.",
                "Entropy — the expected information content of the label.",
                "Trees need no feature scaling and handle mixed types natively.",
                "A single tree is unstable: small data changes reshape it entirely.",
            ),
        ),
        Section(
            heading="Bagging and random forests",
            paragraphs=(
                "Bagging — bootstrap aggregating — trains many models on bootstrap "
                "resamples of the data and averages their predictions. Because the models "
                "make partly independent errors, averaging cancels variance without adding "
                "bias, which is exactly the medicine a deep tree needs.",
                "A random forest is bagging plus one extra source of decorrelation: at each "
                "split only a random subset of features is considered, conventionally the "
                "square root of the total for classification. Each tree is also evaluated on "
                "the roughly 37% of examples its bootstrap sample left out, giving an "
                "out-of-bag error estimate that comes free of any held-out split.",
            ),
        ),
        Section(
            heading="Boosting",
            paragraphs=(
                "Boosting builds models sequentially, each one fitting the errors the "
                "ensemble has so far failed to explain. Gradient boosting formalises this as "
                "gradient descent in function space: every new tree is fitted to the negative "
                "gradient of the loss with respect to the current prediction.",
                "The critical hyperparameter is the learning rate, often called shrinkage, "
                "typically between 0.01 and 0.1. It trades depth of fit against the number "
                "of trees — halving the learning rate roughly doubles the trees you need. "
                "Unlike bagging, boosting reduces bias rather than variance, and it will "
                "overfit if left to run, so the number of estimators is chosen by early "
                "stopping on a validation set.",
            ),
        ),
        Section(
            heading="Choosing between them",
            paragraphs=(
                "On tabular data with a few thousand to a few million rows, gradient-boosted "
                "trees remain the strongest default, ahead of neural networks, because they "
                "handle heterogeneous features and missing values without preprocessing and "
                "need far less tuning to reach a good result.",
                "Random forests are the better choice when you want a robust baseline with "
                "almost no tuning, when you need the out-of-bag estimate, or when training "
                "must be parallel — the trees are independent, so a forest scales linearly "
                "across cores while boosting is inherently sequential.",
            ),
        ),
    ),
)

EMBEDDINGS_EN = Lecture(
    slug="13_word_embeddings_and_language_models",
    title="Word Embeddings and Language Models",
    subtitle="Lecture 7 — from one-hot vectors to contextual representations",
    course=COURSE_EN,
    language="en",
    lecturer="Dr. L. Haddad",
    sections=(
        Section(
            heading="Why one-hot vectors fail",
            paragraphs=(
                "A one-hot vector gives every word its own dimension, so a fifty-thousand "
                "word vocabulary needs fifty thousand dimensions and every pair of words is "
                "equidistant. 'Cat' is exactly as far from 'dog' as it is from 'parliament', "
                "which throws away the one thing a model most needs to generalise.",
                "Distributional semantics offers the fix, in Firth's phrase: you shall know "
                "a word by the company it keeps. If two words appear in similar contexts, "
                "give them similar vectors, and similarity becomes something a model can "
                "compute with.",
            ),
        ),
        Section(
            heading="Static embeddings",
            paragraphs=(
                "Word2vec learns dense vectors, typically 300-dimensional, by predicting "
                "context from a word (skip-gram) or a word from its context (CBOW). "
                "Skip-gram with negative sampling is the variant that scaled: instead of a "
                "softmax over the whole vocabulary it distinguishes true context words from "
                "a handful of sampled noise words, usually five to twenty per positive.",
                "GloVe reaches similar representations from a different direction, "
                "factorising the global word-word co-occurrence matrix instead of scanning "
                "a sliding window. FastText adds character n-grams, which is what lets it "
                "produce a vector for a word it has never seen — decisive for morphologically "
                "rich languages such as Arabic, Turkish and Finnish.",
                "All three share one fatal limitation: a word gets exactly one vector. "
                "'Bank' has a single representation whether the sentence is about a river or "
                "a mortgage.",
            ),
        ),
        Section(
            heading="Contextual embeddings",
            paragraphs=(
                "ELMo and then BERT replaced the lookup table with a function of the whole "
                "sentence, so the vector for 'bank' now depends on its neighbours. BERT is "
                "trained with masked language modelling: 15% of tokens are corrupted and the "
                "model must reconstruct them, which forces it to use both left and right "
                "context.",
                "For retrieval, what matters is the sentence-level vector. Models trained "
                "with a contrastive objective — pulling matching query-passage pairs "
                "together and pushing mismatched ones apart — dramatically outperform "
                "averaging static word vectors. Multilingual models such as BGE-M3 and "
                "LaBSE go further and place translations of the same sentence close together "
                "in a shared space, so an Arabic query can retrieve an English passage.",
            ),
        ),
        Section(
            heading="Cosine similarity and normalisation",
            paragraphs=(
                "Embedding search almost always ranks by cosine similarity, the dot product "
                "of two L2-normalised vectors, which measures angle and ignores magnitude. "
                "Magnitude in an embedding tends to track word frequency rather than "
                "meaning, so discarding it is a feature.",
                "If the vectors are normalised in advance, cosine similarity is just a dot "
                "product, which is why vector databases store normalised vectors and use "
                "inner product as their metric — the same ranking at a fraction of the cost.",
            ),
        ),
    ),
)

RAG_EN = Lecture(
    slug="14_retrieval_augmented_generation",
    title="Retrieval-Augmented Generation",
    subtitle="Lecture 8 — grounding a language model in documents it can cite",
    course=COURSE_EN,
    language="en",
    lecturer="Dr. N. Farouk",
    sections=(
        Section(
            heading="The problem RAG solves",
            paragraphs=(
                "A language model's knowledge is frozen at training time, undated and "
                "unattributable. Ask it about a document it has never seen and it will "
                "produce something fluent and wrong. Retrieval-augmented generation attacks "
                "all three problems at once by retrieving relevant passages at query time "
                "and instructing the model to answer only from them.",
                "The consequence people underestimate is that RAG turns a generation problem "
                "into a retrieval problem. If the right passage is not in the context, no "
                "amount of prompting will save the answer — which is why retrieval quality "
                "must be measured separately and first.",
            ),
        ),
        Section(
            heading="Dense, lexical and hybrid retrieval",
            paragraphs=(
                "Dense retrieval embeds query and passage into a shared vector space and "
                "ranks by cosine similarity. It handles paraphrase and cross-language "
                "matching well, and fails on rare tokens it never learned: product codes, "
                "surnames, chapter numbers.",
                "Lexical retrieval with BM25 scores exact term overlap, weighting rare terms "
                "more heavily and saturating term frequency so a word repeated twenty times "
                "does not dominate. It is exact where dense retrieval is fuzzy, and useless "
                "when the query and the document share no vocabulary.",
                "The two fail in complementary ways, which is why hybrid retrieval beats "
                "either alone. Reciprocal rank fusion combines their ranked lists without "
                "needing their scores to be comparable: each document scores the sum over "
                "retrievers of one divided by k plus its rank, with k conventionally 60. "
                "Rank-based fusion is robust precisely because it never has to normalise a "
                "BM25 score against a cosine similarity.",
            ),
        ),
        Section(
            heading="Reranking",
            paragraphs=(
                "A bi-encoder embeds query and document separately, which is what makes "
                "pre-computing the index possible, but it also means the two never interact "
                "before scoring. A cross-encoder concatenates query and passage and pushes "
                "them through a transformer together, so every query token can attend to "
                "every passage token.",
                "The accuracy gain is large and the cost is prohibitive at corpus scale — "
                "a cross-encoder cannot be pre-computed, so it must run at query time. The "
                "standard architecture is therefore two-stage: retrieve a few dozen "
                "candidates cheaply, then rerank them with the cross-encoder and keep the "
                "top handful.",
            ),
        ),
        Section(
            heading="Grounding, citation and refusal",
            paragraphs=(
                "Grounding is enforced by the prompt and verified by evaluation, never "
                "assumed. The prompt supplies numbered passages and requires an inline "
                "marker after every claim; the answer is then checked by confirming that "
                "each cited passage really does contain the claim it is attached to.",
                "Refusal is the other half and the half that is usually missing. When the "
                "retrieved context does not support an answer the correct output is to say "
                "so, in the language of the question. A system evaluated only on questions "
                "it can answer will look excellent and hallucinate in production, which is "
                "why a serious evaluation set includes questions the corpus cannot answer.",
            ),
        ),
    ),
)

UNSUPERVISED_AR = Lecture(
    slug="15_altaallum_ghayr_almushraf",
    title="التعلّم غير المُشرَف والتجميع",
    subtitle="المحاضرة الخامسة — إيجاد البنية في بيانات بلا أوسمة",
    course=COURSE_AR,
    language="ar",
    lecturer="د. سارة المنصوري",
    sections=(
        Section(
            heading="خوارزمية المتوسّطات-ك",
            paragraphs=(
                "تقسّم خوارزمية المتوسّطات-ك البيانات إلى ك عنقودًا بتكرار خطوتين: إسناد كلّ "
                "نقطة إلى أقرب مركز، ثمّ إعادة حساب كلّ مركز كمتوسّط النقاط المسنَدة إليه. "
                "تتوقّف الخوارزمية حين تستقرّ الإسنادات، وهي مضمونة التقارب لكن إلى نهاية "
                "صغرى محلّية لا عالمية.",
                "لذلك تعتمد النتيجة اعتمادًا شديدًا على التهيئة، وتعالج ذلك تهيئة "
                "المتوسّطات-ك++ التي تختار المراكز الأولى متباعدة باحتمال متناسب مع مربّع "
                "المسافة. ومن قيود الخوارزمية أنّها تفترض عناقيد كروية متقاربة الحجم، فتفشل "
                "على العناقيد المستطيلة أو المتداخلة.",
            ),
            bullets=(
                "الخطوة الأولى: إسناد كلّ نقطة إلى أقرب مركز.",
                "الخطوة الثانية: تحديث كلّ مركز إلى متوسّط عنقوده.",
                "التقارب مضمون إلى نهاية صغرى محلّية.",
                "تحتاج تحديد عدد العناقيد ك مسبقًا.",
            ),
        ),
        Section(
            heading="اختيار عدد العناقيد",
            paragraphs=(
                "لا تعطي دالّة الهدف نفسها إجابة عن عدد العناقيد لأنّها تتناقص دائمًا كلّما "
                "زاد ك. تستعمل طريقة الكوع رسم التشتّت الداخلي مقابل ك والبحث عن الانحناء "
                "الذي يقلّ بعده التحسّن، وهي طريقة بصرية غير حاسمة.",
                "معامل الظلّ أدقّ: يقيس لكلّ نقطة الفرق بين متوسّط بعدها عن نقاط عنقودها "
                "ومتوسّط بعدها عن أقرب عنقود آخر، منسوبًا إلى الأكبر منهما، فتقع قيمته بين "
                "سالب واحد وواحد. القيمة القريبة من الواحد تعني تجميعًا محكمًا، والقريبة من "
                "الصفر تعني نقطة على الحدّ، والسالبة تعني إسنادًا خاطئًا على الأرجح.",
            ),
        ),
        Section(
            heading="التجميع الهرمي والكثافي",
            paragraphs=(
                "يبني التجميع الهرمي التجميعي شجرة بدمج أقرب عنقودين في كلّ خطوة، وينتج "
                "مخطّطًا شجريًّا يمكن قطعه عند أيّ ارتفاع للحصول على أيّ عدد من العناقيد دون "
                "إعادة الحساب. عيبه كلفته التربيعية في الذاكرة، فلا يصلح للبيانات الضخمة.",
                "أمّا خوارزمية دي-بي-سكان فتعرّف العنقود بالكثافة لا بالمسافة إلى مركز، "
                "فتكتشف عناقيد بأشكال اعتباطية وتصنّف النقاط المعزولة ضجيجًا بدل إقحامها في "
                "عنقود. لا تحتاج تحديد عدد العناقيد لكنّها تحتاج ضبط نصف قطر الجوار والحدّ "
                "الأدنى لعدد النقاط، وتضعف حين تتفاوت كثافات العناقيد تفاوتًا كبيرًا.",
            ),
        ),
        Section(
            heading="تقليل الأبعاد",
            paragraphs=(
                "يجد تحليل المكوّنات الرئيسة الاتجاهات المتعامدة ذات أكبر تباين ويسقط "
                "البيانات عليها، فيحتفظ بأكبر قدر من المعلومة بأقلّ عدد من الأبعاد. وهو "
                "تحويل خطّي، ولذلك يفشل حين تكون البنية منحنية.",
                "تصلح خوارزميتا تي-سني ويوماب للتصوّر البصري لأنّهما تحافظان على الجوار "
                "المحلّي، لكن يجب الحذر من تفسير المسافات بينهما: أحجام العناقيد والمسافات "
                "الفاصلة في المخطّط الناتج لا تعكس بالضرورة الأصل، وقراءتها حرفيًّا خطأ شائع.",
            ),
        ),
    ),
)

ETHICS_AR = Lecture(
    slug="16_akhlaqiyat_aldhakaa_alistinaai",
    title="أخلاقيات الذكاء الاصطناعي والانحياز",
    subtitle="المحاضرة السادسة — من أين يأتي الانحياز وكيف يقاس",
    course=COURSE_AR,
    language="ar",
    lecturer="د. سارة المنصوري",
    sections=(
        Section(
            heading="مصادر الانحياز",
            paragraphs=(
                "لا ينشأ الانحياز في النموذج بل يصله من البيانات في الغالب. انحياز التمثيل "
                "يعني أنّ فئة ما ممثَّلة تمثيلًا ناقصًا في بيانات التدريب، فيتعلّم النموذج "
                "عنها أقلّ ويخطئ فيها أكثر. وانحياز القياس يعني أنّ الوسم نفسه وكيل مشوّه عن "
                "الظاهرة المقصودة، كاستعمال عدد التوقيفات وكيلًا عن معدّل الجريمة.",
                "أمّا انحياز التحيّز التاريخي فأخطرها لأنّ البيانات صحيحة تمامًا وتعكس واقعًا "
                "غير عادل، فيتعلّمه النموذج ويعيد إنتاجه على نطاق أوسع وبسرعة أكبر وبمظهر "
                "موضوعي يصعب الاعتراض عليه.",
            ),
        ),
        Section(
            heading="مقاييس العدالة وتعارضها",
            paragraphs=(
                "تشترط التكافؤ الديموغرافي تساوي معدّل التنبّؤ الإيجابي بين المجموعات، بينما "
                "تشترط تكافؤ الفرص تساوي معدّل الإيجاب الصحيح، وتشترط المعايرة أن تعني "
                "الدرجة الاحتمالية الشيء نفسه في كلّ مجموعة.",
                "أُثبِت رياضيًّا أنّ هذه الشروط لا يمكن أن تتحقّق معًا إلّا في حالتين "
                "تافهتين: تساوي معدّلات الأساس بين المجموعات، أو التنبّؤ المثالي. ومعنى ذلك "
                "أنّ اختيار مقياس العدالة قرار قيمي لا تقنيّ، ولا يجوز إخفاؤه خلف لغة "
                "المقاييس.",
            ),
            bullets=(
                "التكافؤ الديموغرافي: تساوي معدّل التنبّؤ الإيجابي.",
                "تكافؤ الفرص: تساوي معدّل الإيجاب الصحيح.",
                "المعايرة: الدرجة تعني الاحتمال نفسه في كلّ مجموعة.",
                "لا يمكن الجمع بينها جميعًا إلّا في حالات تافهة.",
            ),
        ),
        Section(
            heading="الخصوصية والحوسبة المحلّية",
            paragraphs=(
                "إرسال مواد دراسية أو سجلّات طبّية إلى خدمة سحابية يعني التنازل عن السيطرة "
                "عليها: تُخزَّن وتُسجَّل وقد تُستعمَل في التدريب. المعالجة المحلّية تزيل هذه "
                "الفئة من المخاطر من أصلها لأنّ البيانات لا تغادر الجهاز أصلًا.",
                "بديلها التقني حين تتعذّر المعالجة المحلّية هو التعلّم الاتّحادي الذي يرسل "
                "تحديثات النموذج لا البيانات، والخصوصية التفاضلية التي تضيف ضجيجًا معايَرًا "
                "يحدّ من أثر أيّ مثال مفرد. وكلاهما يقايض الدقّة بالخصوصية مقايضة صريحة "
                "قابلة للقياس.",
            ),
        ),
        Section(
            heading="الشفافية والتفسير",
            paragraphs=(
                "تفسير القرار ليس ترفًا حين يمسّ القرار حياة إنسان. تقدّم طرائق مثل شاب "
                "وليم تفسيرات محلّية تنسب مساهمة كلّ سمة في تنبّؤ واحد، وهي تقريبية ويجب "
                "ألّا تُقرأ على أنّها سببية.",
                "وفي الأنظمة المولّدة يقوم مقام التفسير الإسنادُ إلى المصدر: أن يرافق كلّ "
                "ادّعاء مرجع دقيق يمكن للقارئ فتحه والتحقّق منه بنفسه. هذا الشرط هو ما "
                "يحوّل النظام من صندوق أسود يجيب إلى أداة بحث يمكن مراجعتها.",
            ),
        ),
    ),
)

METRICS_AR = Lecture(
    slug="17_taqyeem_alnamadhij_walistirjaa",
    title="تقييم النماذج وأنظمة الاسترجاع",
    subtitle="المحاضرة السابعة — قياس ما يهمّ فعلًا",
    course=COURSE_AR,
    language="ar",
    lecturer="د. سارة المنصوري",
    sections=(
        Section(
            heading="مصفوفة الالتباس",
            paragraphs=(
                "تقع كلّ نتيجة تصنيف ثنائي في إحدى أربع خانات: إيجاب صحيح، وإيجاب كاذب، "
                "وسلب صحيح، وسلب كاذب. الدقّة الكلّية هي نسبة التنبّؤات الصحيحة، وهي مضلّلة "
                "على البيانات غير المتوازنة: كاشف يتنبّأ دائمًا بعدم المرض يحقّق دقّة 99% "
                "على مرض انتشاره 1% دون أن يكشف حالة واحدة.",
                "الإحكام هو نسبة الإيجابات الصحيحة إلى كلّ ما تنبّأ به النظام إيجابًا، "
                "والاستدعاء نسبة الإيجابات الصحيحة إلى كلّ الحالات الموجبة فعلًا. ودرجة إف1 "
                "هي المتوسّط التوافقي بينهما، ولا ترتفع إلّا إذا ارتفعا معًا.",
            ),
            bullets=(
                "الإحكام = الإيجاب الصحيح ÷ (الإيجاب الصحيح + الإيجاب الكاذب).",
                "الاستدعاء = الإيجاب الصحيح ÷ (الإيجاب الصحيح + السلب الكاذب).",
                "إف1 = 2 × الإحكام × الاستدعاء ÷ (الإحكام + الاستدعاء).",
            ),
        ),
        Section(
            heading="مقاييس الاسترجاع المرتَّب",
            paragraphs=(
                "يُقيَّم الاسترجاع على قوائم مرتَّبة، فالموضع مهمّ. الاستدعاء عند ك هو نسبة "
                "الاستعلامات التي ظهرت وثيقتها ذات الصلة ضمن أعلى ك نتيجة. ومتوسّط الرتبة "
                "التبادلية يأخذ مقلوب رتبة أوّل نتيجة صحيحة ثمّ يتوسّطه، فالإصابة في الرتبة "
                "الأولى تساوي واحدًا، وفي الثانية نصفًا، وفي الرابعة ربعًا.",
                "أمّا الكسب التراكمي المخصوم المعيَّر فهو المقياس القياسي حين تكون الصلة "
                "متدرّجة لا ثنائية: يجمع كسب كلّ نتيجة مقسومًا على لوغاريتم الأساس اثنين "
                "لواحد زائد رتبتها، ثمّ يقسم الناتج على قيمة الترتيب المثالي، فتخرج قيمة بين "
                "صفر وواحد قابلة للمقارنة بين استعلامات تختلف في عدد وثائقها ذات الصلة.",
            ),
        ),
        Section(
            heading="تقييم الأنظمة المولّدة",
            paragraphs=(
                "في نظام يجمع الاسترجاع بالتوليد يجب فصل قياس جودة الاسترجاع عن قياس جودة "
                "الإجابة، لأنّ إجابة فصيحة مبنية على مقطع خاطئ أسوأ من لا إجابة. يقيس "
                "الترسيخ ما إذا كان كلّ ادّعاء في الإجابة مدعومًا بالسياق المسترجَع، ويقيس "
                "إحكام الإسناد ما إذا كانت المقاطع المُشار إليها هي المقاطع المستعمَلة فعلًا.",
                "والمحور الثالث الذي يُهمَل غالبًا هو دقّة الامتناع: على مجموعة أسئلة لا "
                "يستطيع المتن الإجابة عنها، كم مرّة يمتنع النظام بدل أن يخترع؟ نظام لا يمتنع "
                "أبدًا لم يحلّ مشكلة الهلوسة بل أخفاها.",
            ),
        ),
        Section(
            heading="مقاييس النظام لا النموذج وحده",
            paragraphs=(
                "لا يكفي قياس الجودة، إذ يعيش المستخدم زمن الاستجابة لا درجة إن-دي-سي-جي. "
                "يجب قياس الوسيط والمئين الخامس والتسعين لكلّ مرحلة على حدة — التضمين "
                "والبحث المعجمي والدمج وإعادة الترتيب والتوليد — لأنّ المتوسّط يخفي الذيل "
                "الذي يشعر به المستخدم فعلًا.",
                "ويجب كذلك قياس ذروة استهلاك الذاكرة وزمن بناء الفهرس وسرعة التوليد "
                "بالرموز في الثانية، وأن تُذكَر هذه الأرقام مقرونة بالعتاد الذي قيست عليه. "
                "رقم بلا عتاد لا معنى له.",
            ),
        ),
    ),
)


LECTURES: tuple[Lecture, ...] = (
    INTRO_ML_EN,
    LINEAR_MODELS_EN,
    NEURAL_NETWORKS_EN,
    TRANSFORMERS_EN,
    EVALUATION_EN,
    INTRO_ML_AR,
    NEURAL_NETWORKS_AR,
    TRANSFORMERS_AR,
    ARABIC_NLP_AR,
    TREES_EN,
    EMBEDDINGS_EN,
    RAG_EN,
    UNSUPERVISED_AR,
    ETHICS_AR,
    METRICS_AR,
)


@dataclass(frozen=True)
class AudioScript:
    """A short spoken lecture summary, rendered with the macOS `say` voice engine."""

    slug: str
    title: str
    language: str
    voice: str
    paragraphs: tuple[str, ...]


AUDIO_EN = AudioScript(
    slug="10_office_hours_regularisation_en",
    title="Office Hours — Regularisation Recap",
    language="en",
    voice="Samantha",
    paragraphs=(
        "Welcome to the recap for lecture one. Today we review regularisation, and the "
        "single question you should be able to answer is: why does adding a penalty to "
        "the loss improve performance on data the model has never seen?",
        "Start with L2 regularisation, also called ridge regression or weight decay. It "
        "adds lambda times the sum of the squared weights to the loss. Because the "
        "penalty grows quadratically, it shrinks large weights hard and small weights "
        "gently, so the weights end up smoothly distributed and none of them dominates.",
        "L1 regularisation adds lambda times the sum of the absolute weights instead. Its "
        "gradient has constant magnitude, so it keeps pushing small weights all the way "
        "to exactly zero. That gives you a sparse model, and sparsity is feature "
        "selection you get for free.",
        "Dropout is different in kind. During training each unit is switched off "
        "independently with probability p, typically zero point five in a fully connected "
        "layer. The network cannot rely on any single unit, so it learns redundant "
        "representations, and at test time you effectively average over an enormous "
        "ensemble of thinned networks.",
        "Finally, early stopping. Watch the validation loss, and stop when it has not "
        "improved for a set number of epochs, which we call the patience. Then restore "
        "the best checkpoint. It costs nothing and it is often the strongest single "
        "regulariser you have. That is all for today.",
    ),
)

AUDIO_AR = AudioScript(
    slug="11_saaat_maktabiya_alintibah_ar",
    title="ساعات مكتبية — مراجعة آليّة الانتباه",
    language="ar",
    voice="Majed",
    paragraphs=(
        "أهلًا بكم في مراجعة المحاضرة الثالثة. سنراجع اليوم آليّة الانتباه، والسؤال الذي "
        "ينبغي أن تجيبوا عنه هو: لماذا حلّ الانتباه محلّ الشبكات التكرارية؟",
        "السبب الأوّل هو طول المسار. في الشبكة التكرارية يحتاج الرمز الأوّل والرمز الأخير "
        "إلى عدد خطوات يساوي المسافة بينهما، أمّا في الانتباه الذاتي فالمسافة خطوة واحدة "
        "دائمًا، ولذلك تُتعلَّم التبعيات البعيدة أسهل بكثير.",
        "السبب الثاني هو التوازي. الشبكة التكرارية تعالج الرموز واحدًا بعد واحد فلا يمكن "
        "توزيعها على العتاد، بينما يحسب الانتباه كلّ المواضع دفعة واحدة في عملية ضرب "
        "مصفوفات، وهذا ما جعل تدريب النماذج الضخمة ممكنًا أصلًا.",
        "أمّا الثمن فهو الكلفة التربيعية. مصفوفة الانتباه حجمها مربّع طول التسلسل، فإذا "
        "ضاعفتم طول السياق تضاعفت الكلفة أربع مرّات، وهذا هو سبب قِصَر نوافذ السياق "
        "تاريخيًّا.",
        "وتذكّروا القسمة على الجذر التربيعي لبعد المفتاح. من دونها تكبر الجداءات القياسية "
        "وتتشبّع دالّة سوفت-ماكس ويتلاشى التدرّج فيتعثّر التدريب. إلى اللقاء في المحاضرة "
        "القادمة.",
    ),
)

AUDIO_SCRIPTS: tuple[AudioScript, ...] = (AUDIO_EN, AUDIO_AR)
