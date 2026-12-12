import type { Reference, SectionInfo } from '../types'

/**
 * Fixture data for the mock API client.
 *
 * These are five well-known public arXiv papers, referenced by their real
 * arXiv IDs (the architecture docs require real identifiers, not invented
 * ones). Text is condensed/paraphrased mock content — enough to exercise
 * discovery, sections, references, in-paper search, and cited answers.
 */

export interface ChunkFixture {
  section_path: string
  section_level: number
  page_start: number
  page_end: number
  text: string
}

export interface PaperFixture {
  external_id: string
  title: string
  authors: string[]
  /** YYYY-MM-DD */
  published: string
  year: number
  abstract: string
  categories: string[]
  sections: SectionInfo[]
  references: Reference[]
  chunks: ChunkFixture[]
  /** Simulates a PDF that fails extraction on the first add; a retry succeeds. */
  failFirstAdd?: boolean
  failErrorMessage?: string
}

/**
 * A real arXiv record with metadata only. The mock derives its document
 * structure (abstract chunks) when it is added, so discovery and
 * add/search/ask work offline without handcrafting every PDF.
 */
export interface CorpusPaper {
  external_id: string
  title: string
  authors: string[]
  /** YYYY-MM-DD */
  published: string
  year: number
  abstract: string
}

const attentionReferences: Reference[] = [
  'Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. ICLR.',
  'Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735-1780.',
  {
    authors: ['Sutskever, I.', 'Vinyals, O.', 'Le, Q. V.'],
    title: 'Sequence to sequence learning with neural networks',
    year: 2014,
    venue: 'NeurIPS',
  },
  'Vaswani, A., et al. (2017). Attention is all you need. arXiv preprint arXiv:1706.03762.',
]

const bertReferences: Reference[] = [
  'Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. NAACL.',
  {
    authors: ['Liu, Y.', 'Ott, M.', 'Goyal, N.', 'Du, J.', 'Joshi, M.', 'Chen, D.', 'Levy, O.', 'Lewis, M.', 'Zettlemoyer, L.', 'Stoyanov, V.'],
    title: 'RoBERTa: A robustly optimized BERT pretraining approach',
    year: 2019,
    venue: 'arXiv preprint',
  },
  'Rajpurkar, P., Zhang, R., Lopyrev, K., & Liang, P. (2016). SQuAD: 100,000+ questions for machine comprehension of text. EMNLP.',
]

const resnetReferences: Reference[] = [
  'He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR.',
  'Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. NeurIPS.',
  {
    authors: ['Simonyan, K.', 'Zisserman, A.'],
    title: 'Very deep convolutional networks for large-scale image recognition',
    year: 2014,
    venue: 'ICLR',
  },
  'Russakovsky, O., et al. (2015). ImageNet large scale visual recognition challenge. IJCV.',
]

const seq2seqReferences: Reference[] = [
  'Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. NeurIPS.',
  'Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. ICLR.',
  'Mikolov, T., et al. (2013). Distributed representations of words and phrases and their compositionality. NeurIPS.',
]

const gpt3References: Reference[] = [
  'Brown, T., et al. (2020). Language models are few-shot learners. arXiv preprint arXiv:2005.14165.',
  'Radford, A., et al. (2019). Language models are unsupervised multitask learners. OpenAI technical report.',
  {
    authors: ['Wei, J.', 'Wang, T.', 'Schuurmans, D.', 'Bosma, M.', 'Ichter, B.', 'Xia, F.', 'Chi, E.', 'Le, Q.', 'Zhou, D.'],
    title: 'Chain-of-thought prompting elicits reasoning in large language models',
    year: 2022,
    venue: 'NeurIPS',
  },
  'Rajani, N., McCann, B., Xiong, C., & Socher, R. (2019). Explain yourself! Leveraging language models for commonsense reasoning. ACL.',
]

export const FIXTURE_PAPERS: PaperFixture[] = [
  {
    external_id: '1706.03762',
    title: 'Attention Is All You Need',
    authors: ['Ashish Vaswani', 'Noam Shazeer', 'Niki Parmar', 'Jakob Uszkoreit', 'Llion Jones', 'Aidan N. Gomez', 'Łukasz Kaiser', 'Illia Polosukhin'],
    published: '2017-06-12',
    year: 2017,
    abstract:
      'The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train.',
    categories: ['cs.CL', 'cs.LG'],
    sections: [
      { path: 'Abstract', level: 0, chunk_count: 1, page_start: 1, page_end: 1 },
      { path: '1 Introduction', level: 1, chunk_count: 1, page_start: 1, page_end: 2 },
      { path: '3 Model Architecture > 3.2 Attention', level: 2, chunk_count: 2, page_start: 4, page_end: 6 },
      { path: '4 Results', level: 1, chunk_count: 2, page_start: 7, page_end: 8 },
      { path: '5 Conclusion', level: 1, chunk_count: 1, page_start: 9, page_end: 9 },
    ],
    references: attentionReferences,
    chunks: [
      {
        section_path: 'Abstract',
        section_level: 0,
        page_start: 1,
        page_end: 1,
        text: 'The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train.',
      },
      {
        section_path: '1 Introduction',
        section_level: 1,
        page_start: 1,
        page_end: 2,
        text: 'Recurrent neural networks, long short-term memory and gated recurrent neural networks in particular, have been firmly established as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation. The fundamental constraint of sequential computation remains an obstacle for parallelization across examples.',
      },
      {
        section_path: '3 Model Architecture > 3.2 Attention',
        section_level: 2,
        page_start: 4,
        page_end: 4,
        text: 'We call our particular attention Scaled Dot-Product Attention. The input consists of queries and keys of dimension d_k, and values of dimension d_v. We compute the dot products of the query with all keys, divide each by the square root of d_k, and apply a softmax function to obtain the weights on the values.',
      },
      {
        section_path: '3 Model Architecture > 3.2 Attention',
        section_level: 2,
        page_start: 5,
        page_end: 5,
        text: 'Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. For the Transformer we use eight parallel attention layers, or heads. In all layers we employ a residual connection around each of the two sub-layers, followed by layer normalization.',
      },
      {
        section_path: '4 Results',
        section_level: 1,
        page_start: 7,
        page_end: 7,
        text: 'On the WMT 2014 English-to-German translation task, the big transformer model outperforms the best previously reported models, including ensembles, by more than 2.0 BLEU, establishing a new single-model state-of-the-art BLEU score of 28.4 after training for three and a half days on eight GPUs.',
      },
      {
        section_path: '4 Results',
        section_level: 1,
        page_start: 8,
        page_end: 8,
        text: 'On the WMT 2014 English-to-French translation task, our big model achieves a BLEU score of 41.8, outperforming all previously published models at a fraction of the training cost of the previous state-of-the-art model, training for one day on eight GPUs.',
      },
      {
        section_path: '5 Conclusion',
        section_level: 1,
        page_start: 9,
        page_end: 9,
        text: 'In this work, we presented the Transformer, the first sequence transduction model based entirely on attention, replacing the recurrent layers most commonly used in encoder-decoder architectures with multi-headed self-attention. Future work includes applying the model to other tasks such as text and images.',
      },
    ],
  },
  {
    external_id: '1810.04805',
    title: 'BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding',
    authors: ['Jacob Devlin', 'Ming-Wei Chang', 'Kenton Lee', 'Kristina Toutanova'],
    published: '2018-10-11',
    year: 2018,
    abstract:
      'We introduce a new language representation model called BERT, which stands for Bidirectional Encoder Representations from Transformers. BERT is designed to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers. The pre-trained model can be fine-tuned with one additional output layer to create state-of-the-art models for a wide range of tasks.',
    categories: ['cs.CL'],
    sections: [
      { path: 'Abstract', level: 0, chunk_count: 1, page_start: 1, page_end: 1 },
      { path: '1 Introduction', level: 1, chunk_count: 1, page_start: 1, page_end: 2 },
      { path: '3 Method > 3.2 Masked LM', level: 2, chunk_count: 1, page_start: 4, page_end: 4 },
      { path: '4 Experiments', level: 1, chunk_count: 2, page_start: 7, page_end: 9 },
      { path: '5 Conclusion', level: 1, chunk_count: 1, page_start: 9, page_end: 9 },
    ],
    references: bertReferences,
    chunks: [
      {
        section_path: 'Abstract',
        section_level: 0,
        page_start: 1,
        page_end: 1,
        text: 'We introduce a new language representation model called BERT, which stands for Bidirectional Encoder Representations from Transformers. BERT is designed to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers. This deep bidirectional pre-training has led to improvements on a broad range of language understanding tasks.',
      },
      {
        section_path: '1 Introduction',
        section_level: 1,
        page_start: 1,
        page_end: 2,
        text: 'Language model pre-training has been shown to be effective for many natural language processing tasks. There are two existing strategies for applying pre-trained language representations to downstream tasks: feature-based and fine-tuning. BERT unifies these by fine-tuning all pre-trained parameters with minimal task-specific parameters.',
      },
      {
        section_path: '3 Method > 3.2 Masked LM',
        section_level: 2,
        page_start: 4,
        page_end: 4,
        text: 'In order to train a deep bidirectional representation, we randomly mask some percentage of the input tokens, and then predict those masked tokens. We refer to this procedure as a masked language model, or MLM, which can be viewed as a form of cloze task.',
      },
      {
        section_path: '4 Experiments',
        section_level: 1,
        page_start: 7,
        page_end: 7,
        text: 'On the GLUE benchmark, BERT achieves an average score of 79.6, outperforming the prior state of the art by 7.7 points on the GLUE leaderboard at the time of submission. The model fine-tunes in less than one hour on a single cloud TPU.',
      },
      {
        section_path: '4 Experiments',
        section_level: 1,
        page_start: 8,
        page_end: 9,
        text: 'BERT improves the state of the art on eleven natural language processing tasks by a substantial margin, including 80.5 percent accuracy on SQuAD v1.1 question answering and 86.7 F1 on SQuAD v2.0, without task-specific architectures or task-specific pre-training.',
      },
      {
        section_path: '5 Conclusion',
        section_level: 1,
        page_start: 9,
        page_end: 9,
        text: 'BERT is a simple and effective language representation model that can be fine-tuned with one additional output layer to create state-of-the-art models for a wide range of tasks, including question answering and language inference, without substantial task-specific architecture modifications.',
      },
    ],
  },
  {
    external_id: '1512.03385',
    title: 'Deep Residual Learning for Image Recognition',
    authors: ['Kaiming He', 'Xiangyu Zhang', 'Shaoqing Ren', 'Jian Sun'],
    published: '2015-12-10',
    year: 2015,
    abstract:
      'Deeper neural networks are more difficult to train. We present a residual learning framework to ease the training of networks that are substantially deeper than those used previously. We explicitly reformulate the layers as learning residual functions with reference to the layer inputs, instead of learning unreferenced functions.',
    categories: ['cs.CV'],
    sections: [
      { path: 'Abstract', level: 0, chunk_count: 1, page_start: 1, page_end: 1 },
      { path: '1 Introduction', level: 1, chunk_count: 1, page_start: 1, page_end: 2 },
      { path: '3 Residual Learning', level: 1, chunk_count: 2, page_start: 3, page_end: 4 },
      { path: '4 Experiments', level: 1, chunk_count: 1, page_start: 6, page_end: 7 },
      { path: '5 Conclusion', level: 1, chunk_count: 1, page_start: 8, page_end: 8 },
    ],
    references: resnetReferences,
    chunks: [
      {
        section_path: 'Abstract',
        section_level: 0,
        page_start: 1,
        page_end: 1,
        text: 'Deeper neural networks are more difficult to train. We present a residual learning framework to ease the training of networks that are substantially deeper than those used previously. We explicitly reformulate the layers as learning residual functions with reference to the layer inputs, instead of learning unreferenced functions.',
      },
      {
        section_path: '1 Introduction',
        section_level: 1,
        page_start: 1,
        page_end: 2,
        text: 'Deep residual nets are foundations of our submissions to ImageNet and COCO detection, where we won the first places on the tasks of ImageNet detection, localization, COCO detection, and COCO segmentation. The effectiveness of very deep networks drives further questions of depth for general visual recognition.',
      },
      {
        section_path: '3 Residual Learning',
        section_level: 1,
        page_start: 3,
        page_end: 3,
        text: 'We hypothesize that it is easier to optimize the residual mapping than to optimize the original, unreferenced mapping. To the extreme, if an identity mapping were optimal, it would be easier to push the residual to zero than to fit an identity mapping by a stack of nonlinear layers.',
      },
      {
        section_path: '3 Residual Learning',
        section_level: 1,
        page_start: 4,
        page_end: 4,
        text: 'The shortcut connections simply perform identity mapping, and their outputs are added to the outputs of the stacked layers. The added dimensions must be equal, which is achieved by projection shortcuts when the dimensions increase, and these shortcuts introduce no extra parameter or computational complexity.',
      },
      {
        section_path: '4 Experiments',
        section_level: 1,
        page_start: 6,
        page_end: 7,
        text: 'We evaluate our method on the ImageNet 2012 classification dataset and show that residual nets are easier to optimize and gain accuracy from considerably increased depth. Our 152-layer residual net achieves a top-5 validation error of 4.49 percent on the ImageNet test set.',
      },
      {
        section_path: '5 Conclusion',
        section_level: 1,
        page_start: 8,
        page_end: 8,
        text: 'We presented a deep residual learning framework that eases the training of very deep networks, and obtained improved results across a wide range of visual recognition tasks with substantially deeper networks than previously used.',
      },
    ],
  },
  {
    external_id: '1409.0473',
    title: 'Sequence to Sequence Learning with Neural Networks',
    authors: ['Ilya Sutskever', 'Oriol Vinyals', 'Quoc V. Le'],
    published: '2014-09-03',
    year: 2014,
    abstract:
      'Neural Network based sequence-to-sequence models have enjoyed great success in machine translation. We present a general end-to-end approach to sequence learning that makes minimal assumptions on the sequence structure and uses a single LSTM network.',
    categories: ['cs.CL', 'cs.LG'],
    sections: [
      { path: 'Abstract', level: 0, chunk_count: 1, page_start: 1, page_end: 1 },
      { path: '1 Introduction', level: 1, chunk_count: 1, page_start: 1, page_end: 2 },
      { path: '2 Model', level: 1, chunk_count: 1, page_start: 3, page_end: 3 },
      { path: '4 Results', level: 1, chunk_count: 1, page_start: 6, page_end: 6 },
      { path: '5 Conclusion', level: 1, chunk_count: 1, page_start: 7, page_end: 7 },
    ],
    references: seq2seqReferences,
    // First add fails (simulates a poor text layer); a retry succeeds.
    failFirstAdd: true,
    failErrorMessage: 'No extractable text found in PDF',
    chunks: [
      {
        section_path: 'Abstract',
        section_level: 0,
        page_start: 1,
        page_end: 1,
        text: 'Neural Network based sequence-to-sequence models have enjoyed great success in machine translation. We present a general end-to-end approach to sequence learning that makes minimal assumptions on the sequence structure and uses a single LSTM network.',
      },
      {
        section_path: '1 Introduction',
        section_level: 1,
        page_start: 1,
        page_end: 2,
        text: 'The dominant approach to neural machine translation uses a recurrent neural network to encode the source sentence and another recurrent neural network to decode the target sentence, treating the problem as a classification task over the entire target vocabulary.',
      },
      {
        section_path: '2 Model',
        section_level: 1,
        page_start: 3,
        page_end: 3,
        text: 'Our model has three main components: an encoder LSTM that reads the source sentence and produces a fixed-length vector, a decoder LSTM that generates the target sentence from that vector, and a softmax layer over the target vocabulary.',
      },
      {
        section_path: '4 Results',
        section_level: 1,
        page_start: 6,
        page_end: 6,
        text: 'On an English-to-German translation task, the model achieves a BLEU score of 34.8 on the WMT 2014 test set, and on English-to-French it achieves a BLEU score of 39.2 using beam search, using no external resources other than the parallel training data.',
      },
      {
        section_path: '5 Conclusion',
        section_level: 1,
        page_start: 7,
        page_end: 7,
        text: 'Sequence-to-sequence learning with neural networks is a simple and effective approach that can be applied end to end with no external resources other than parallel text, and it forms the basis for many later translation systems.',
      },
    ],
  },
  {
    external_id: '2005.14165',
    title: 'Language Models are Few-Shot Learners',
    authors: ['Tom B. Brown', 'Benjamin Mann', 'Nick Ryder', 'Melanie Subbiah', 'Jared Kaplan', 'Prafulla Dhariwal', 'Arvind Neelakantan', 'Pranav Shyam', 'Girish Sastry', 'Amanda Askell'],
    published: '2020-05-28',
    year: 2020,
    abstract:
      'We show that scaling up language models greatly improves task-agnostic, few-shot performance, sometimes even reaching competitiveness with prior state-of-the-art fine-tuning approaches. We train GPT-3, an autoregressive language model with 175 billion parameters, and test its performance in the few-shot setting.',
    categories: ['cs.CL'],
    sections: [
      { path: 'Abstract', level: 0, chunk_count: 1, page_start: 1, page_end: 1 },
      { path: '1 Introduction', level: 1, chunk_count: 1, page_start: 1, page_end: 3 },
      { path: '3 Approach > 3.2 Few-Shot', level: 2, chunk_count: 1, page_start: 6, page_end: 6 },
      { path: '4 Results', level: 1, chunk_count: 1, page_start: 15, page_end: 16 },
      { path: '5 Limitations', level: 1, chunk_count: 1, page_start: 24, page_end: 24 },
      { path: '6 Conclusion', level: 1, chunk_count: 1, page_start: 25, page_end: 25 },
    ],
    references: gpt3References,
    chunks: [
      {
        section_path: 'Abstract',
        section_level: 0,
        page_start: 1,
        page_end: 1,
        text: 'We show that scaling up language models greatly improves task-agnostic, few-shot performance, sometimes even reaching competitiveness with prior state-of-the-art fine-tuning approaches. We train GPT-3, an autoregressive language model with 175 billion parameters, and test its performance in the few-shot setting without any gradient updates or fine-tuning.',
      },
      {
        section_path: '1 Introduction',
        section_level: 1,
        page_start: 1,
        page_end: 3,
        text: 'Recent work has shown that adding an objective during pre-training of a language model can enable strong performance on downstream tasks without any gradient updates. Large language models have been shown to be strong in-context learners when conditioned on a small number of task demonstrations.',
      },
      {
        section_path: '3 Approach > 3.2 Few-Shot',
        section_level: 2,
        page_start: 6,
        page_end: 6,
        text: 'We focus on the general few-shot setting, where the model is given a description of the task and a small number of demonstrations as conditioning, and is expected to complete the rest of the prompt without any gradient updates or parameter changes.',
      },
      {
        section_path: '4 Results',
        section_level: 1,
        page_start: 15,
        page_end: 16,
        text: 'In the few-shot setting, GPT-3 achieves strong performance on reading comprehension, question answering, and cloze tasks, and it is able to perform simple arithmetic tasks with accuracy that improves with model size, sometimes matching fine-tuned baselines.',
      },
      {
        section_path: '5 Limitations',
        section_level: 1,
        page_start: 24,
        page_end: 24,
        text: 'Despite the strong few-shot performance, GPT-3 still has weaknesses: it struggles with core aspects of natural language understanding such as logical chaining, and its generated text can be repetitive or implausible for some inputs.',
      },
      {
        section_path: '6 Conclusion',
        section_level: 1,
        page_start: 25,
        page_end: 25,
        text: 'We introduced GPT-3, an autoregressive language model with 175 billion parameters, and demonstrated that scaling can produce strong few-shot learners across a wide range of language tasks without task-specific fine-tuning.',
      },
    ],
  },
]

/**
 * Broader demo corpus of real arXiv papers (verified against the arXiv API on
 * 2026-12-12: id, title, authors, date and abstract). Metadata only: the mock
 * derives each paper's document structure from its abstract when it is added,
 * so arbitrary topic queries (RAG, transformers, computer vision, RL, …)
 * resolve without handcrafting dozens of PDFs. Real identifiers only.
 */
export const CORPUS_PAPERS: CorpusPaper[] = [
  {
    external_id: "2201.11903",
    title: "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
    authors: ["Jason Wei","Xuezhi Wang","Dale Schuurmans","Maarten Bosma","Brian Ichter","Fei Xia","Ed Chi","Quoc Le","Denny Zhou"],
    published: "2022-01-28",
    year: 2022,
    abstract: "We explore how generating a chain of thought -- a series of intermediate reasoning steps -- significantly improves the ability of large language models to perform complex reasoning. In particular, we show how such reasoning abilities emerge naturally in sufficiently large language models via a simple method called chain of thought prompting, where a few chain of thought demonstrations are provided as exemplars in prompting. Experiments on three large language models show that chain of thought prompting improves performance on a range of arithmetic, commonsense, and symbolic reasoning tasks. The empirical gains can be striking. For instance, prompting a 540B-parameter language model with just eight chain of thought exemplars achieves state of the art accuracy on the GSM8K benchmark of math word problems, surpassing even finetuned GPT-3 with a verifier.",
  },
  {
    external_id: "2310.06825",
    title: "Mistral 7B",
    authors: ["Albert Q. Jiang","Alexandre Sablayrolles","Arthur Mensch","Chris Bamford","Devendra Singh Chaplot","Diego de las Casas","Florian Bressand","Gianna Lengyel","Guillaume Lample","Lucile Saulnier","Lélio Renard Lavaud","Marie-Anne Lachaux","Pierre Stock","Teven Le Scao","Thibaut Lavril","Thomas Wang","Timothée Lacroix","William El Sayed"],
    published: "2023-10-10",
    year: 2023,
    abstract: "We introduce Mistral 7B v0.1, a 7-billion-parameter language model engineered for superior performance and efficiency. Mistral 7B outperforms Llama 2 13B across all evaluated benchmarks, and Llama 1 34B in reasoning, mathematics, and code generation. Our model leverages grouped-query attention (GQA) for faster inference, coupled with sliding window attention (SWA) to effectively handle sequences of arbitrary length with a reduced inference cost. We also provide a model fine-tuned to follow instructions, Mistral 7B -- Instruct, that surpasses the Llama 2 13B -- Chat model both on human and automated benchmarks. Our models are released under the Apache 2.0 license.",
  },
  {
    external_id: "2303.08774",
    title: "GPT-4 Technical Report",
    authors: [" OpenAI","Josh Achiam","Steven Adler","Sandhini Agarwal","Lama Ahmad","Ilge Akkaya","Florencia Leoni Aleman","Diogo Almeida","Janko Altenschmidt","Sam Altman","Shyamal Anadkat","Red Avila","Igor Babuschkin","Suchir Balaji","Valerie Balcom","Paul Baltescu","Haiming Bao","Mohammad Bavarian","Jeff Belgum","Irwan Bello","Jake Berdine","Gabriel Bernadett-Shapiro","Christopher Berner","Lenny Bogdonoff","Oleg Boiko","Madelaine Boyd","Anna-Luisa Brakman","Greg Brockman","Tim Brooks","Miles Brundage","Kevin Button","Trevor Cai","Rosie Campbell","Andrew Cann","Brittany Carey","Chelsea Carlson","Rory Carmichael","Brooke Chan","Che Chang","Fotis Chantzis","Derek Chen","Sully Chen","Ruby Chen","Jason Chen","Mark Chen","Ben Chess","Chester Cho","Casey Chu","Hyung Won Chung","Dave Cummings","Jeremiah Currier","Yunxing Dai","Cory Decareaux","Thomas Degry","Noah Deutsch","Damien Deville","Arka Dhar","David Dohan","Steve Dowling","Sheila Dunning","Adrien Ecoffet","Atty Eleti","Tyna Eloundou","David Farhi","Liam Fedus","Niko Felix","Simón Posada Fishman","Juston Forte","Isabella Fulford","Leo Gao","Elie Georges","Christian Gibson","Vik Goel","Tarun Gogineni","Gabriel Goh","Rapha Gontijo-Lopes","Jonathan Gordon","Morgan Grafstein","Scott Gray","Ryan Greene","Joshua Gross","Shixiang Shane Gu","Yufei Guo","Chris Hallacy","Jesse Han","Jeff Harris","Yuchen He","Mike Heaton","Johannes Heidecke","Chris Hesse","Alan Hickey","Wade Hickey","Peter Hoeschele","Brandon Houghton","Kenny Hsu","Shengli Hu","Xin Hu","Joost Huizinga","Shantanu Jain","Shawn Jain","Joanne Jang","Angela Jiang","Roger Jiang","Haozhun Jin","Denny Jin","Shino Jomoto","Billie Jonn","Heewoo Jun","Tomer Kaftan","Łukasz Kaiser","Ali Kamali","Ingmar Kanitscheider","Nitish Shirish Keskar","Tabarak Khan","Logan Kilpatrick","Jong Wook Kim","Christina Kim","Yongjik Kim","Jan Hendrik Kirchner","Jamie Kiros","Matt Knight","Daniel Kokotajlo","Łukasz Kondraciuk","Andrew Kondrich","Aris Konstantinidis","Kyle Kosic","Gretchen Krueger","Vishal Kuo","Michael Lampe","Ikai Lan","Teddy Lee","Jan Leike","Jade Leung","Daniel Levy","Chak Ming Li","Rachel Lim","Molly Lin","Stephanie Lin","Mateusz Litwin","Theresa Lopez","Ryan Lowe","Patricia Lue","Anna Makanju","Kim Malfacini","Sam Manning","Todor Markov","Yaniv Markovski","Bianca Martin","Katie Mayer","Andrew Mayne","Bob McGrew","Scott Mayer McKinney","Christine McLeavey","Paul McMillan","Jake McNeil","David Medina","Aalok Mehta","Jacob Menick","Luke Metz","Andrey Mishchenko","Pamela Mishkin","Vinnie Monaco","Evan Morikawa","Daniel Mossing","Tong Mu","Mira Murati","Oleg Murk","David Mély","Ashvin Nair","Reiichiro Nakano","Rajeev Nayak","Arvind Neelakantan","Richard Ngo","Hyeonwoo Noh","Long Ouyang","Cullen O'Keefe","Jakub Pachocki","Alex Paino","Joe Palermo","Ashley Pantuliano","Giambattista Parascandolo","Joel Parish","Emy Parparita","Alex Passos","Mikhail Pavlov","Andrew Peng","Adam Perelman","Filipe de Avila Belbute Peres","Michael Petrov","Henrique Ponde de Oliveira Pinto"," Michael"," Pokorny","Michelle Pokrass","Vitchyr H. Pong","Tolly Powell","Alethea Power","Boris Power","Elizabeth Proehl","Raul Puri","Alec Radford","Jack Rae","Aditya Ramesh","Cameron Raymond","Francis Real","Kendra Rimbach","Carl Ross","Bob Rotsted","Henri Roussez","Nick Ryder","Mario Saltarelli","Ted Sanders","Shibani Santurkar","Girish Sastry","Heather Schmidt","David Schnurr","John Schulman","Daniel Selsam","Kyla Sheppard","Toki Sherbakov","Jessica Shieh","Sarah Shoker","Pranav Shyam","Szymon Sidor","Eric Sigler","Maddie Simens","Jordan Sitkin","Katarina Slama","Ian Sohl","Benjamin Sokolowsky","Yang Song","Natalie Staudacher","Felipe Petroski Such","Natalie Summers","Ilya Sutskever","Jie Tang","Nikolas Tezak","Madeleine B. Thompson","Phil Tillet","Amin Tootoonchian","Elizabeth Tseng","Preston Tuggle","Nick Turley","Jerry Tworek","Juan Felipe Cerón Uribe","Andrea Vallone","Arun Vijayvergiya","Chelsea Voss","Carroll Wainwright","Justin Jay Wang","Alvin Wang","Ben Wang","Jonathan Ward","Jason Wei","CJ Weinmann","Akila Welihinda","Peter Welinder","Jiayi Weng","Lilian Weng","Matt Wiethoff","Dave Willner","Clemens Winter","Samuel Wolrich","Hannah Wong","Lauren Workman","Sherwin Wu","Jeff Wu","Michael Wu","Kai Xiao","Tao Xu","Sarah Yoo","Kevin Yu","Qiming Yuan","Wojciech Zaremba","Rowan Zellers","Chong Zhang","Marvin Zhang","Shengjia Zhao","Tianhao Zheng","Juntang Zhuang","William Zhuk","Barret Zoph"],
    published: "2023-03-15",
    year: 2023,
    abstract: "We report the development of GPT-4, a large-scale, multimodal model which can accept image and text inputs and produce text outputs. While less capable than humans in many real-world scenarios, GPT-4 exhibits human-level performance on various professional and academic benchmarks, including passing a simulated bar exam with a score around the top 10% of test takers. GPT-4 is a Transformer-based model pre-trained to predict the next token in a document. The post-training alignment process results in improved performance on measures of factuality and adherence to desired behavior. A core component of this project was developing infrastructure and optimization methods that behave predictably across a wide range of scales. This allowed us to accurately predict some aspects of GPT-4's performance based on models trained with no more than 1/1,000th the compute of GPT-4.",
  },
  {
    external_id: "2004.12832",
    title: "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT",
    authors: ["Omar Khattab","Matei Zaharia"],
    published: "2020-04-27",
    year: 2020,
    abstract: "Recent progress in Natural Language Understanding (NLU) is driving fast-paced advances in Information Retrieval (IR), largely owed to fine-tuning deep language models (LMs) for document ranking. While remarkably effective, the ranking models based on these LMs increase computational cost by orders of magnitude over prior approaches, particularly as they must feed each query-document pair through a massive neural network to compute a single relevance score. To tackle this, we present ColBERT, a novel ranking model that adapts deep LMs (in particular, BERT) for efficient retrieval. ColBERT introduces a late interaction architecture that independently encodes the query and the document using BERT and then employs a cheap yet powerful interaction step that models their fine-grained similarity. By delaying and yet retaining this fine-granular interaction, ColBERT can leverage the expressiveness of deep LMs while simultaneously gaining the ability to pre-compute document representations offline, considerably speeding up query processing. Beyond reducing the cost of re-ranking the documents retrieved by a traditional model, ColBERT's pruning-friendly interaction mechanism enables leveraging vector-similarity indexes for end-to-end retrieval directly from a large document collection. We extensively evaluate ColBERT using two recent passage search datasets. Results show that ColBERT's effectiveness is competitive with existing BERT-based models (and outperforms every non-BERT baseline), while executing two orders-of-magnitude faster and requiring four orders-of-magnitude fewer FLOPs per query.",
  },
  {
    external_id: "2004.04906",
    title: "Dense Passage Retrieval for Open-Domain Question Answering",
    authors: ["Vladimir Karpukhin","Barlas Oğuz","Sewon Min","Patrick Lewis","Ledell Wu","Sergey Edunov","Danqi Chen","Wen-tau Yih"],
    published: "2020-04-10",
    year: 2020,
    abstract: "Open-domain question answering relies on efficient passage retrieval to select candidate contexts, where traditional sparse vector space models, such as TF-IDF or BM25, are the de facto method. In this work, we show that retrieval can be practically implemented using dense representations alone, where embeddings are learned from a small number of questions and passages by a simple dual-encoder framework. When evaluated on a wide range of open-domain QA datasets, our dense retriever outperforms a strong Lucene-BM25 system largely by 9%-19% absolute in terms of top-20 passage retrieval accuracy, and helps our end-to-end QA system establish new state-of-the-art on multiple open-domain QA benchmarks.",
  },
  {
    external_id: "1910.10683",
    title: "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer",
    authors: ["Colin Raffel","Noam Shazeer","Adam Roberts","Katherine Lee","Sharan Narang","Michael Matena","Yanqi Zhou","Wei Li","Peter J. Liu"],
    published: "2019-10-23",
    year: 2019,
    abstract: "Transfer learning, where a model is first pre-trained on a data-rich task before being fine-tuned on a downstream task, has emerged as a powerful technique in natural language processing (NLP). The effectiveness of transfer learning has given rise to a diversity of approaches, methodology, and practice. In this paper, we explore the landscape of transfer learning techniques for NLP by introducing a unified framework that converts all text-based language problems into a text-to-text format. Our systematic study compares pre-training objectives, architectures, unlabeled data sets, transfer approaches, and other factors on dozens of language understanding tasks. By combining the insights from our exploration with scale and our new ``Colossal Clean Crawled Corpus'', we achieve state-of-the-art results on many benchmarks covering summarization, question answering, text classification, and more. To facilitate future work on transfer learning for NLP, we release our data set, pre-trained models, and code.",
  },
  {
    external_id: "2002.08909",
    title: "REALM: Retrieval-Augmented Language Model Pre-Training",
    authors: ["Kelvin Guu","Kenton Lee","Zora Tung","Panupong Pasupat","Ming-Wei Chang"],
    published: "2020-02-10",
    year: 2020,
    abstract: "Language model pre-training has been shown to capture a surprising amount of world knowledge, crucial for NLP tasks such as question answering. However, this knowledge is stored implicitly in the parameters of a neural network, requiring ever-larger networks to cover more facts. To capture knowledge in a more modular and interpretable way, we augment language model pre-training with a latent knowledge retriever, which allows the model to retrieve and attend over documents from a large corpus such as Wikipedia, used during pre-training, fine-tuning and inference. For the first time, we show how to pre-train such a knowledge retriever in an unsupervised manner, using masked language modeling as the learning signal and backpropagating through a retrieval step that considers millions of documents. We demonstrate the effectiveness of Retrieval-Augmented Language Model pre-training (REALM) by fine-tuning on the challenging task of Open-domain Question Answering (Open-QA). We compare against state-of-the-art models for both explicit and implicit knowledge storage on three popular Open-QA benchmarks, and find that we outperform all previous methods by a significant margin (4-16% absolute accuracy), while also providing qualitative benefits such as interpretability and modularity.",
  },
  {
    external_id: "1908.10084",
    title: "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    authors: ["Nils Reimers","Iryna Gurevych"],
    published: "2019-08-27",
    year: 2019,
    abstract: "BERT (Devlin et al., 2018) and RoBERTa (Liu et al., 2019) has set a new state-of-the-art performance on sentence-pair regression tasks like semantic textual similarity (STS). However, it requires that both sentences are fed into the network, which causes a massive computational overhead: Finding the most similar pair in a collection of 10,000 sentences requires about 50 million inference computations (~65 hours) with BERT. The construction of BERT makes it unsuitable for semantic similarity search as well as for unsupervised tasks like clustering. In this publication, we present Sentence-BERT (SBERT), a modification of the pretrained BERT network that use siamese and triplet network structures to derive semantically meaningful sentence embeddings that can be compared using cosine-similarity. This reduces the effort for finding the most similar pair from 65 hours with BERT / RoBERTa to about 5 seconds with SBERT, while maintaining the accuracy from BERT. We evaluate SBERT and SRoBERTa on common STS tasks and transfer learning tasks, where it outperforms other state-of-the-art sentence embeddings methods.",
  },
  {
    external_id: "2112.09118",
    title: "Unsupervised Dense Information Retrieval with Contrastive Learning",
    authors: ["Gautier Izacard","Mathilde Caron","Lucas Hosseini","Sebastian Riedel","Piotr Bojanowski","Armand Joulin","Edouard Grave"],
    published: "2021-12-16",
    year: 2021,
    abstract: "Recently, information retrieval has seen the emergence of dense retrievers, using neural networks, as an alternative to classical sparse methods based on term-frequency. These models have obtained state-of-the-art results on datasets and tasks where large training sets are available. However, they do not transfer well to new applications with no training data, and are outperformed by unsupervised term-frequency methods such as BM25. In this work, we explore the limits of contrastive learning as a way to train unsupervised dense retrievers and show that it leads to strong performance in various retrieval settings. On the BEIR benchmark our unsupervised model outperforms BM25 on 11 out of 15 datasets for the Recall@100. When used as pre-training before fine-tuning, either on a few thousands in-domain examples or on the large MS~MARCO dataset, our contrastive model leads to improvements on the BEIR benchmark. Finally, we evaluate our approach for multi-lingual retrieval, where training data is even scarcer than for English, and show that our approach leads to strong unsupervised performance. Our model also exhibits strong cross-lingual transfer when fine-tuned on supervised English data only and evaluated on low resources language such as Swahili. We show that our unsupervised models can perform cross-lingual retrieval between different scripts, such as retrieving English documents from Arabic queries, which would not be possible with term matching methods.",
  },
  {
    external_id: "2007.01282",
    title: "Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering",
    authors: ["Gautier Izacard","Edouard Grave"],
    published: "2020-07-02",
    year: 2020,
    abstract: "Generative models for open domain question answering have proven to be competitive, without resorting to external knowledge. While promising, this approach requires to use models with billions of parameters, which are expensive to train and query. In this paper, we investigate how much these models can benefit from retrieving text passages, potentially containing evidence. We obtain state-of-the-art results on the Natural Questions and TriviaQA open benchmarks. Interestingly, we observe that the performance of this method significantly improves when increasing the number of retrieved passages. This is evidence that generative models are good at aggregating and combining evidence from multiple passages.",
  },
  {
    external_id: "2005.11401",
    title: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
    authors: ["Patrick Lewis","Ethan Perez","Aleksandra Piktus","Fabio Petroni","Vladimir Karpukhin","Naman Goyal","Heinrich Küttler","Mike Lewis","Wen-tau Yih","Tim Rocktäschel","Sebastian Riedel","Douwe Kiela"],
    published: "2020-05-22",
    year: 2020,
    abstract: "Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks. However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks, their performance lags behind task-specific architectures. Additionally, providing provenance for their decisions and updating their world knowledge remain open research problems. Pre-trained models with a differentiable access mechanism to explicit non-parametric memory can overcome this issue, but have so far been only investigated for extractive downstream tasks. We explore a general-purpose fine-tuning recipe for retrieval-augmented generation (RAG) -- models which combine pre-trained parametric and non-parametric memory for language generation. We introduce RAG models where the parametric memory is a pre-trained seq2seq model and the non-parametric memory is a dense vector index of Wikipedia, accessed with a pre-trained neural retriever. We compare two RAG formulations, one which conditions on the same retrieved passages across the whole generated sequence, the other can use different passages per token. We fine-tune and evaluate our models on a wide range of knowledge-intensive NLP tasks and set the state-of-the-art on three open domain QA tasks, outperforming parametric seq2seq models and task-specific retrieve-and-extract architectures. For language generation tasks, we find that RAG models generate more specific, diverse and factual language than a state-of-the-art parametric-only seq2seq baseline.",
  },
  {
    external_id: "2302.13971",
    title: "LLaMA: Open and Efficient Foundation Language Models",
    authors: ["Hugo Touvron","Thibaut Lavril","Gautier Izacard","Xavier Martinet","Marie-Anne Lachaux","Timothée Lacroix","Baptiste Rozière","Naman Goyal","Eric Hambro","Faisal Azhar","Aurelien Rodriguez","Armand Joulin","Edouard Grave","Guillaume Lample"],
    published: "2023-02-27",
    year: 2023,
    abstract: "We introduce LLaMA, a collection of foundation language models ranging from 7B to 65B parameters. We train our models on trillions of tokens, and show that it is possible to train state-of-the-art models using publicly available datasets exclusively, without resorting to proprietary and inaccessible datasets. In particular, LLaMA-13B outperforms GPT-3 (175B) on most benchmarks, and LLaMA-65B is competitive with the best models, Chinchilla-70B and PaLM-540B. We release all our models to the research community.",
  },
  {
    external_id: "2203.02155",
    title: "Training language models to follow instructions with human feedback",
    authors: ["Long Ouyang","Jeff Wu","Xu Jiang","Diogo Almeida","Carroll L. Wainwright","Pamela Mishkin","Chong Zhang","Sandhini Agarwal","Katarina Slama","Alex Ray","John Schulman","Jacob Hilton","Fraser Kelton","Luke Miller","Maddie Simens","Amanda Askell","Peter Welinder","Paul Christiano","Jan Leike","Ryan Lowe"],
    published: "2022-03-04",
    year: 2022,
    abstract: "Making language models bigger does not inherently make them better at following a user's intent. For example, large language models can generate outputs that are untruthful, toxic, or simply not helpful to the user. In other words, these models are not aligned with their users. In this paper, we show an avenue for aligning language models with user intent on a wide range of tasks by fine-tuning with human feedback. Starting with a set of labeler-written prompts and prompts submitted through the OpenAI API, we collect a dataset of labeler demonstrations of the desired model behavior, which we use to fine-tune GPT-3 using supervised learning. We then collect a dataset of rankings of model outputs, which we use to further fine-tune this supervised model using reinforcement learning from human feedback. We call the resulting models InstructGPT. In human evaluations on our prompt distribution, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having 100x fewer parameters. Moreover, InstructGPT models show improvements in truthfulness and reductions in toxic output generation while having minimal performance regressions on public NLP datasets. Even though InstructGPT still makes simple mistakes, our results show that fine-tuning with human feedback is a promising direction for aligning language models with human intent.",
  },
  {
    external_id: "2106.09685",
    title: "LoRA: Low-Rank Adaptation of Large Language Models",
    authors: ["Edward J. Hu","Yelong Shen","Phillip Wallis","Zeyuan Allen-Zhu","Yuanzhi Li","Shean Wang","Lu Wang","Weizhu Chen"],
    published: "2021-06-17",
    year: 2021,
    abstract: "An important paradigm of natural language processing consists of large-scale pre-training on general domain data and adaptation to particular tasks or domains. As we pre-train larger models, full fine-tuning, which retrains all model parameters, becomes less feasible. Using GPT-3 175B as an example -- deploying independent instances of fine-tuned models, each with 175B parameters, is prohibitively expensive. We propose Low-Rank Adaptation, or LoRA, which freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture, greatly reducing the number of trainable parameters for downstream tasks. Compared to GPT-3 175B fine-tuned with Adam, LoRA can reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times. LoRA performs on-par or better than fine-tuning in model quality on RoBERTa, DeBERTa, GPT-2, and GPT-3, despite having fewer trainable parameters, a higher training throughput, and, unlike adapters, no additional inference latency. We also provide an empirical investigation into rank-deficiency in language model adaptation, which sheds light on the efficacy of LoRA. We release a package that facilitates the integration of LoRA with PyTorch models and provide our implementations and model checkpoints for RoBERTa, DeBERTa, and GPT-2 at https://github.com/microsoft/LoRA.",
  },
  {
    external_id: "2002.05709",
    title: "A Simple Framework for Contrastive Learning of Visual Representations",
    authors: ["Ting Chen","Simon Kornblith","Mohammad Norouzi","Geoffrey Hinton"],
    published: "2020-02-13",
    year: 2020,
    abstract: "This paper presents SimCLR: a simple framework for contrastive learning of visual representations. We simplify recently proposed contrastive self-supervised learning algorithms without requiring specialized architectures or a memory bank. In order to understand what enables the contrastive prediction tasks to learn useful representations, we systematically study the major components of our framework. We show that (1) composition of data augmentations plays a critical role in defining effective predictive tasks, (2) introducing a learnable nonlinear transformation between the representation and the contrastive loss substantially improves the quality of the learned representations, and (3) contrastive learning benefits from larger batch sizes and more training steps compared to supervised learning. By combining these findings, we are able to considerably outperform previous methods for self-supervised and semi-supervised learning on ImageNet. A linear classifier trained on self-supervised representations learned by SimCLR achieves 76.5% top-1 accuracy, which is a 7% relative improvement over previous state-of-the-art, matching the performance of a supervised ResNet-50. When fine-tuned on only 1% of the labels, we achieve 85.8% top-5 accuracy, outperforming AlexNet with 100X fewer labels.",
  },
  {
    external_id: "2103.00020",
    title: "Learning Transferable Visual Models From Natural Language Supervision",
    authors: ["Alec Radford","Jong Wook Kim","Chris Hallacy","Aditya Ramesh","Gabriel Goh","Sandhini Agarwal","Girish Sastry","Amanda Askell","Pamela Mishkin","Jack Clark","Gretchen Krueger","Ilya Sutskever"],
    published: "2021-02-26",
    year: 2021,
    abstract: "State-of-the-art computer vision systems are trained to predict a fixed set of predetermined object categories. This restricted form of supervision limits their generality and usability since additional labeled data is needed to specify any other visual concept. Learning directly from raw text about images is a promising alternative which leverages a much broader source of supervision. We demonstrate that the simple pre-training task of predicting which caption goes with which image is an efficient and scalable way to learn SOTA image representations from scratch on a dataset of 400 million (image, text) pairs collected from the internet. After pre-training, natural language is used to reference learned visual concepts (or describe new ones) enabling zero-shot transfer of the model to downstream tasks. We study the performance of this approach by benchmarking on over 30 different existing computer vision datasets, spanning tasks such as OCR, action recognition in videos, geo-localization, and many types of fine-grained object classification. The model transfers non-trivially to most tasks and is often competitive with a fully supervised baseline without the need for any dataset specific training. For instance, we match the accuracy of the original ResNet-50 on ImageNet zero-shot without needing to use any of the 1.28 million training examples it was trained on. We release our code and pre-trained model weights at https://github.com/OpenAI/CLIP.",
  },
  {
    external_id: "2003.08934",
    title: "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis",
    authors: ["Ben Mildenhall","Pratul P. Srinivasan","Matthew Tancik","Jonathan T. Barron","Ravi Ramamoorthi","Ren Ng"],
    published: "2020-03-19",
    year: 2020,
    abstract: "We present a method that achieves state-of-the-art results for synthesizing novel views of complex scenes by optimizing an underlying continuous volumetric scene function using a sparse set of input views. Our algorithm represents a scene using a fully-connected (non-convolutional) deep network, whose input is a single continuous 5D coordinate (spatial location $(x,y,z)$ and viewing direction $(θ, φ)$) and whose output is the volume density and view-dependent emitted radiance at that spatial location. We synthesize views by querying 5D coordinates along camera rays and use classic volume rendering techniques to project the output colors and densities into an image. Because volume rendering is naturally differentiable, the only input required to optimize our representation is a set of images with known camera poses. We describe how to effectively optimize neural radiance fields to render photorealistic novel views of scenes with complicated geometry and appearance, and demonstrate results that outperform prior work on neural rendering and view synthesis. View synthesis results are best viewed as videos, so we urge readers to view our supplementary video for convincing comparisons.",
  },
  {
    external_id: "2210.03629",
    title: "ReAct: Synergizing Reasoning and Acting in Language Models",
    authors: ["Shunyu Yao","Jeffrey Zhao","Dian Yu","Nan Du","Izhak Shafran","Karthik Narasimhan","Yuan Cao"],
    published: "2022-10-06",
    year: 2022,
    abstract: "While large language models (LLMs) have demonstrated impressive capabilities across tasks in language understanding and interactive decision making, their abilities for reasoning (e.g. chain-of-thought prompting) and acting (e.g. action plan generation) have primarily been studied as separate topics. In this paper, we explore the use of LLMs to generate both reasoning traces and task-specific actions in an interleaved manner, allowing for greater synergy between the two: reasoning traces help the model induce, track, and update action plans as well as handle exceptions, while actions allow it to interface with external sources, such as knowledge bases or environments, to gather additional information. We apply our approach, named ReAct, to a diverse set of language and decision making tasks and demonstrate its effectiveness over state-of-the-art baselines, as well as improved human interpretability and trustworthiness over methods without reasoning or acting components. Concretely, on question answering (HotpotQA) and fact verification (Fever), ReAct overcomes issues of hallucination and error propagation prevalent in chain-of-thought reasoning by interacting with a simple Wikipedia API, and generates human-like task-solving trajectories that are more interpretable than baselines without reasoning traces. On two interactive decision making benchmarks (ALFWorld and WebShop), ReAct outperforms imitation and reinforcement learning methods by an absolute success rate of 34% and 10% respectively, while being prompted with only one or two in-context examples. Project site with code: https://react-lm.github.io",
  },
  {
    external_id: "1802.05365",
    title: "Deep contextualized word representations",
    authors: ["Matthew E. Peters","Mark Neumann","Mohit Iyyer","Matt Gardner","Christopher Clark","Kenton Lee","Luke Zettlemoyer"],
    published: "2018-02-15",
    year: 2018,
    abstract: "We introduce a new type of deep contextualized word representation that models both (1) complex characteristics of word use (e.g., syntax and semantics), and (2) how these uses vary across linguistic contexts (i.e., to model polysemy). Our word vectors are learned functions of the internal states of a deep bidirectional language model (biLM), which is pre-trained on a large text corpus. We show that these representations can be easily added to existing models and significantly improve the state of the art across six challenging NLP problems, including question answering, textual entailment and sentiment analysis. We also present an analysis showing that exposing the deep internals of the pre-trained network is crucial, allowing downstream models to mix different types of semi-supervision signals.",
  },
  {
    external_id: "1606.05250",
    title: "SQuAD: 100,000+ Questions for Machine Comprehension of Text",
    authors: ["Pranav Rajpurkar","Jian Zhang","Konstantin Lopyrev","Percy Liang"],
    published: "2016-06-16",
    year: 2016,
    abstract: "We present the Stanford Question Answering Dataset (SQuAD), a new reading comprehension dataset consisting of 100,000+ questions posed by crowdworkers on a set of Wikipedia articles, where the answer to each question is a segment of text from the corresponding reading passage. We analyze the dataset to understand the types of reasoning required to answer the questions, leaning heavily on dependency and constituency trees. We build a strong logistic regression model, which achieves an F1 score of 51.0%, a significant improvement over a simple baseline (20%). However, human performance (86.8%) is much higher, indicating that the dataset presents a good challenge problem for future research. The dataset is freely available at https://stanford-qa.com",
  },
  {
    external_id: "1907.11692",
    title: "RoBERTa: A Robustly Optimized BERT Pretraining Approach",
    authors: ["Yinhan Liu","Myle Ott","Naman Goyal","Jingfei Du","Mandar Joshi","Danqi Chen","Omer Levy","Mike Lewis","Luke Zettlemoyer","Veselin Stoyanov"],
    published: "2019-07-26",
    year: 2019,
    abstract: "Language model pretraining has led to significant performance gains but careful comparison between different approaches is challenging. Training is computationally expensive, often done on private datasets of different sizes, and, as we will show, hyperparameter choices have significant impact on the final results. We present a replication study of BERT pretraining (Devlin et al., 2019) that carefully measures the impact of many key hyperparameters and training data size. We find that BERT was significantly undertrained, and can match or exceed the performance of every model published after it. Our best model achieves state-of-the-art results on GLUE, RACE and SQuAD. These results highlight the importance of previously overlooked design choices, and raise questions about the source of recently reported improvements. We release our models and code.",
  },
  {
    external_id: "2312.00752",
    title: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
    authors: ["Albert Gu","Tri Dao"],
    published: "2023-12-01",
    year: 2023,
    abstract: "Foundation models, now powering most of the exciting applications in deep learning, are almost universally based on the Transformer architecture and its core attention module. Many subquadratic-time architectures such as linear attention, gated convolution and recurrent models, and structured state space models (SSMs) have been developed to address Transformers' computational inefficiency on long sequences, but they have not performed as well as attention on important modalities such as language. We identify that a key weakness of such models is their inability to perform content-based reasoning, and make several improvements. First, simply letting the SSM parameters be functions of the input addresses their weakness with discrete modalities, allowing the model to selectively propagate or forget information along the sequence length dimension depending on the current token. Second, even though this change prevents the use of efficient convolutions, we design a hardware-aware parallel algorithm in recurrent mode. We integrate these selective SSMs into a simplified end-to-end neural network architecture without attention or even MLP blocks (Mamba). Mamba enjoys fast inference (5$\\times$ higher throughput than Transformers) and linear scaling in sequence length, and its performance improves on real data up to million-length sequences. As a general sequence model backbone, Mamba achieves state-of-the-art performance across several modalities such as language, audio, and genomics. On language modeling, our Mamba-3B model outperforms Transformers of the same size and matches Transformers twice its size, both in pretraining and downstream evaluation.",
  },
  {
    external_id: "1506.02640",
    title: "You Only Look Once: Unified, Real-Time Object Detection",
    authors: ["Joseph Redmon","Santosh Divvala","Ross Girshick","Ali Farhadi"],
    published: "2015-06-08",
    year: 2015,
    abstract: "We present YOLO, a new approach to object detection. Prior work on object detection repurposes classifiers to perform detection. Instead, we frame object detection as a regression problem to spatially separated bounding boxes and associated class probabilities. A single neural network predicts bounding boxes and class probabilities directly from full images in one evaluation. Since the whole detection pipeline is a single network, it can be optimized end-to-end directly on detection performance. Our unified architecture is extremely fast. Our base YOLO model processes images in real-time at 45 frames per second. A smaller version of the network, Fast YOLO, processes an astounding 155 frames per second while still achieving double the mAP of other real-time detectors. Compared to state-of-the-art detection systems, YOLO makes more localization errors but is far less likely to predict false detections where nothing exists. Finally, YOLO learns very general representations of objects. It outperforms all other detection methods, including DPM and R-CNN, by a wide margin when generalizing from natural images to artwork on both the Picasso Dataset and the People-Art Dataset.",
  },
  {
    external_id: "2111.06377",
    title: "Masked Autoencoders Are Scalable Vision Learners",
    authors: ["Kaiming He","Xinlei Chen","Saining Xie","Yanghao Li","Piotr Dollár","Ross Girshick"],
    published: "2021-11-11",
    year: 2021,
    abstract: "This paper shows that masked autoencoders (MAE) are scalable self-supervised learners for computer vision. Our MAE approach is simple: we mask random patches of the input image and reconstruct the missing pixels. It is based on two core designs. First, we develop an asymmetric encoder-decoder architecture, with an encoder that operates only on the visible subset of patches (without mask tokens), along with a lightweight decoder that reconstructs the original image from the latent representation and mask tokens. Second, we find that masking a high proportion of the input image, e.g., 75%, yields a nontrivial and meaningful self-supervisory task. Coupling these two designs enables us to train large models efficiently and effectively: we accelerate training (by 3x or more) and improve accuracy. Our scalable approach allows for learning high-capacity models that generalize well: e.g., a vanilla ViT-Huge model achieves the best accuracy (87.8%) among methods that use only ImageNet-1K data. Transfer performance in downstream tasks outperforms supervised pre-training and shows promising scaling behavior.",
  },
  {
    external_id: "1703.06870",
    title: "Mask R-CNN",
    authors: ["Kaiming He","Georgia Gkioxari","Piotr Dollár","Ross Girshick"],
    published: "2017-03-20",
    year: 2017,
    abstract: "We present a conceptually simple, flexible, and general framework for object instance segmentation. Our approach efficiently detects objects in an image while simultaneously generating a high-quality segmentation mask for each instance. The method, called Mask R-CNN, extends Faster R-CNN by adding a branch for predicting an object mask in parallel with the existing branch for bounding box recognition. Mask R-CNN is simple to train and adds only a small overhead to Faster R-CNN, running at 5 fps. Moreover, Mask R-CNN is easy to generalize to other tasks, e.g., allowing us to estimate human poses in the same framework. We show top results in all three tracks of the COCO suite of challenges, including instance segmentation, bounding-box object detection, and person keypoint detection. Without bells and whistles, Mask R-CNN outperforms all existing, single-model entries on every task, including the COCO 2016 challenge winners. We hope our simple and effective approach will serve as a solid baseline and help ease future research in instance-level recognition. Code has been made available at: https://github.com/facebookresearch/Detectron",
  },
  {
    external_id: "1505.04597",
    title: "U-Net: Convolutional Networks for Biomedical Image Segmentation",
    authors: ["Olaf Ronneberger","Philipp Fischer","Thomas Brox"],
    published: "2015-05-18",
    year: 2015,
    abstract: "There is large consent that successful training of deep networks requires many thousand annotated training samples. In this paper, we present a network and training strategy that relies on the strong use of data augmentation to use the available annotated samples more efficiently. The architecture consists of a contracting path to capture context and a symmetric expanding path that enables precise localization. We show that such a network can be trained end-to-end from very few images and outperforms the prior best method (a sliding-window convolutional network) on the ISBI challenge for segmentation of neuronal structures in electron microscopic stacks. Using the same network trained on transmitted light microscopy images (phase contrast and DIC) we won the ISBI cell tracking challenge 2015 in these categories by a large margin. Moreover, the network is fast. Segmentation of a 512x512 image takes less than a second on a recent GPU. The full implementation (based on Caffe) and the trained networks are available at http://lmb.informatik.uni-freiburg.de/people/ronneber/u-net .",
  },
  {
    external_id: "2205.14135",
    title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
    authors: ["Tri Dao","Daniel Y. Fu","Stefano Ermon","Atri Rudra","Christopher Ré"],
    published: "2022-05-27",
    year: 2022,
    abstract: "Transformers are slow and memory-hungry on long sequences, since the time and memory complexity of self-attention are quadratic in sequence length. Approximate attention methods have attempted to address this problem by trading off model quality to reduce the compute complexity, but often do not achieve wall-clock speedup. We argue that a missing principle is making attention algorithms IO-aware -- accounting for reads and writes between levels of GPU memory. We propose FlashAttention, an IO-aware exact attention algorithm that uses tiling to reduce the number of memory reads/writes between GPU high bandwidth memory (HBM) and GPU on-chip SRAM. We analyze the IO complexity of FlashAttention, showing that it requires fewer HBM accesses than standard attention, and is optimal for a range of SRAM sizes. We also extend FlashAttention to block-sparse attention, yielding an approximate attention algorithm that is faster than any existing approximate attention method. FlashAttention trains Transformers faster than existing baselines: 15% end-to-end wall-clock speedup on BERT-large (seq. length 512) compared to the MLPerf 1.1 training speed record, 3$\\times$ speedup on GPT-2 (seq. length 1K), and 2.4$\\times$ speedup on long-range arena (seq. length 1K-4K). FlashAttention and block-sparse FlashAttention enable longer context in Transformers, yielding higher quality models (0.7 better perplexity on GPT-2 and 6.4 points of lift on long-document classification) and entirely new capabilities: the first Transformers to achieve better-than-chance performance on the Path-X challenge (seq. length 16K, 61.4% accuracy) and Path-256 (seq. length 64K, 63.1% accuracy).",
  },
  {
    external_id: "2010.11929",
    title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
    authors: ["Alexey Dosovitskiy","Lucas Beyer","Alexander Kolesnikov","Dirk Weissenborn","Xiaohua Zhai","Thomas Unterthiner","Mostafa Dehghani","Matthias Minderer","Georg Heigold","Sylvain Gelly","Jakob Uszkoreit","Neil Houlsby"],
    published: "2020-10-22",
    year: 2020,
    abstract: "While the Transformer architecture has become the de-facto standard for natural language processing tasks, its applications to computer vision remain limited. In vision, attention is either applied in conjunction with convolutional networks, or used to replace certain components of convolutional networks while keeping their overall structure in place. We show that this reliance on CNNs is not necessary and a pure transformer applied directly to sequences of image patches can perform very well on image classification tasks. When pre-trained on large amounts of data and transferred to multiple mid-sized or small image recognition benchmarks (ImageNet, CIFAR-100, VTAB, etc.), Vision Transformer (ViT) attains excellent results compared to state-of-the-art convolutional networks while requiring substantially fewer computational resources to train.",
  },
  {
    external_id: "1710.10903",
    title: "Graph Attention Networks",
    authors: ["Petar Veličković","Guillem Cucurull","Arantxa Casanova","Adriana Romero","Pietro Liò","Yoshua Bengio"],
    published: "2017-10-30",
    year: 2017,
    abstract: "We present graph attention networks (GATs), novel neural network architectures that operate on graph-structured data, leveraging masked self-attentional layers to address the shortcomings of prior methods based on graph convolutions or their approximations. By stacking layers in which nodes are able to attend over their neighborhoods' features, we enable (implicitly) specifying different weights to different nodes in a neighborhood, without requiring any kind of costly matrix operation (such as inversion) or depending on knowing the graph structure upfront. In this way, we address several key challenges of spectral-based graph neural networks simultaneously, and make our model readily applicable to inductive as well as transductive problems. Our GAT models have achieved or matched state-of-the-art results across four established transductive and inductive graph benchmarks: the Cora, Citeseer and Pubmed citation network datasets, as well as a protein-protein interaction dataset (wherein test graphs remain unseen during training).",
  },
  {
    external_id: "1909.08053",
    title: "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism",
    authors: ["Mohammad Shoeybi","Mostofa Patwary","Raul Puri","Patrick LeGresley","Jared Casper","Bryan Catanzaro"],
    published: "2019-09-17",
    year: 2019,
    abstract: "Recent work in language modeling demonstrates that training large transformer models advances the state of the art in Natural Language Processing applications. However, very large models can be quite difficult to train due to memory constraints. In this work, we present our techniques for training very large transformer models and implement a simple, efficient intra-layer model parallel approach that enables training transformer models with billions of parameters. Our approach does not require a new compiler or library changes, is orthogonal and complimentary to pipeline model parallelism, and can be fully implemented with the insertion of a few communication operations in native PyTorch. We illustrate this approach by converging transformer based models up to 8.3 billion parameters using 512 GPUs. We sustain 15.1 PetaFLOPs across the entire application with 76% scaling efficiency when compared to a strong single GPU baseline that sustains 39 TeraFLOPs, which is 30% of peak FLOPs. To demonstrate that large language models can further advance the state of the art (SOTA), we train an 8.3 billion parameter transformer language model similar to GPT-2 and a 3.9 billion parameter model similar to BERT. We show that careful attention to the placement of layer normalization in BERT-like models is critical to achieving increased performance as the model size grows. Using the GPT-2 model we achieve SOTA results on the WikiText103 (10.8 compared to SOTA perplexity of 15.8) and LAMBADA (66.5% compared to SOTA accuracy of 63.2%) datasets. Our BERT model achieves SOTA results on the RACE dataset (90.9% compared to SOTA accuracy of 89.4%).",
  },
  {
    external_id: "1312.6114",
    title: "Auto-Encoding Variational Bayes",
    authors: ["Diederik P Kingma","Max Welling"],
    published: "2013-12-20",
    year: 2013,
    abstract: "How can we perform efficient inference and learning in directed probabilistic models, in the presence of continuous latent variables with intractable posterior distributions, and large datasets? We introduce a stochastic variational inference and learning algorithm that scales to large datasets and, under some mild differentiability conditions, even works in the intractable case. Our contributions are two-fold. First, we show that a reparameterization of the variational lower bound yields a lower bound estimator that can be straightforwardly optimized using standard stochastic gradient methods. Second, we show that for i.i.d. datasets with continuous latent variables per datapoint, posterior inference can be made especially efficient by fitting an approximate inference model (also called a recognition model) to the intractable posterior using the proposed lower bound estimator. Theoretical advantages are reflected in experimental results.",
  },
  {
    external_id: "2006.11239",
    title: "Denoising Diffusion Probabilistic Models",
    authors: ["Jonathan Ho","Ajay Jain","Pieter Abbeel"],
    published: "2020-06-19",
    year: 2020,
    abstract: "We present high quality image synthesis results using diffusion probabilistic models, a class of latent variable models inspired by considerations from nonequilibrium thermodynamics. Our best results are obtained by training on a weighted variational bound designed according to a novel connection between diffusion probabilistic models and denoising score matching with Langevin dynamics, and our models naturally admit a progressive lossy decompression scheme that can be interpreted as a generalization of autoregressive decoding. On the unconditional CIFAR10 dataset, we obtain an Inception score of 9.46 and a state-of-the-art FID score of 3.17. On 256x256 LSUN, we obtain sample quality similar to ProgressiveGAN. Our implementation is available at https://github.com/hojonathanho/diffusion",
  },
  {
    external_id: "2112.10752",
    title: "High-Resolution Image Synthesis with Latent Diffusion Models",
    authors: ["Robin Rombach","Andreas Blattmann","Dominik Lorenz","Patrick Esser","Björn Ommer"],
    published: "2021-12-20",
    year: 2021,
    abstract: "By decomposing the image formation process into a sequential application of denoising autoencoders, diffusion models (DMs) achieve state-of-the-art synthesis results on image data and beyond. Additionally, their formulation allows for a guiding mechanism to control the image generation process without retraining. However, since these models typically operate directly in pixel space, optimization of powerful DMs often consumes hundreds of GPU days and inference is expensive due to sequential evaluations. To enable DM training on limited computational resources while retaining their quality and flexibility, we apply them in the latent space of powerful pretrained autoencoders. In contrast to previous work, training diffusion models on such a representation allows for the first time to reach a near-optimal point between complexity reduction and detail preservation, greatly boosting visual fidelity. By introducing cross-attention layers into the model architecture, we turn diffusion models into powerful and flexible generators for general conditioning inputs such as text or bounding boxes and high-resolution synthesis becomes possible in a convolutional manner. Our latent diffusion models (LDMs) achieve a new state of the art for image inpainting and highly competitive performance on various tasks, including unconditional image generation, semantic scene synthesis, and super-resolution, while significantly reducing computational requirements compared to pixel-based DMs. Code is available at https://github.com/CompVis/latent-diffusion .",
  },
  {
    external_id: "2204.14198",
    title: "Flamingo: a Visual Language Model for Few-Shot Learning",
    authors: ["Jean-Baptiste Alayrac","Jeff Donahue","Pauline Luc","Antoine Miech","Iain Barr","Yana Hasson","Karel Lenc","Arthur Mensch","Katie Millican","Malcolm Reynolds","Roman Ring","Eliza Rutherford","Serkan Cabi","Tengda Han","Zhitao Gong","Sina Samangooei","Marianne Monteiro","Jacob Menick","Sebastian Borgeaud","Andrew Brock","Aida Nematzadeh","Sahand Sharifzadeh","Mikolaj Binkowski","Ricardo Barreira","Oriol Vinyals","Andrew Zisserman","Karen Simonyan"],
    published: "2022-04-29",
    year: 2022,
    abstract: "Building models that can be rapidly adapted to novel tasks using only a handful of annotated examples is an open challenge for multimodal machine learning research. We introduce Flamingo, a family of Visual Language Models (VLM) with this ability. We propose key architectural innovations to: (i) bridge powerful pretrained vision-only and language-only models, (ii) handle sequences of arbitrarily interleaved visual and textual data, and (iii) seamlessly ingest images or videos as inputs. Thanks to their flexibility, Flamingo models can be trained on large-scale multimodal web corpora containing arbitrarily interleaved text and images, which is key to endow them with in-context few-shot learning capabilities. We perform a thorough evaluation of our models, exploring and measuring their ability to rapidly adapt to a variety of image and video tasks. These include open-ended tasks such as visual question-answering, where the model is prompted with a question which it has to answer; captioning tasks, which evaluate the ability to describe a scene or an event; and close-ended tasks such as multiple-choice visual question-answering. For tasks lying anywhere on this spectrum, a single Flamingo model can achieve a new state of the art with few-shot learning, simply by prompting the model with task-specific examples. On numerous benchmarks, Flamingo outperforms models fine-tuned on thousands of times more task-specific data.",
  },
  {
    external_id: "1502.03167",
    title: "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift",
    authors: ["Sergey Ioffe","Christian Szegedy"],
    published: "2015-02-11",
    year: 2015,
    abstract: "Training Deep Neural Networks is complicated by the fact that the distribution of each layer's inputs changes during training, as the parameters of the previous layers change. This slows down the training by requiring lower learning rates and careful parameter initialization, and makes it notoriously hard to train models with saturating nonlinearities. We refer to this phenomenon as internal covariate shift, and address the problem by normalizing layer inputs. Our method draws its strength from making normalization a part of the model architecture and performing the normalization for each training mini-batch. Batch Normalization allows us to use much higher learning rates and be less careful about initialization. It also acts as a regularizer, in some cases eliminating the need for Dropout. Applied to a state-of-the-art image classification model, Batch Normalization achieves the same accuracy with 14 times fewer training steps, and beats the original model by a significant margin. Using an ensemble of batch-normalized networks, we improve upon the best published result on ImageNet classification: reaching 4.9% top-5 validation error (and 4.8% test error), exceeding the accuracy of human raters.",
  },
  {
    external_id: "1707.06347",
    title: "Proximal Policy Optimization Algorithms",
    authors: ["John Schulman","Filip Wolski","Prafulla Dhariwal","Alec Radford","Oleg Klimov"],
    published: "2017-07-20",
    year: 2017,
    abstract: "We propose a new family of policy gradient methods for reinforcement learning, which alternate between sampling data through interaction with the environment, and optimizing a \"surrogate\" objective function using stochastic gradient ascent. Whereas standard policy gradient methods perform one gradient update per data sample, we propose a novel objective function that enables multiple epochs of minibatch updates. The new methods, which we call proximal policy optimization (PPO), have some of the benefits of trust region policy optimization (TRPO), but they are much simpler to implement, more general, and have better sample complexity (empirically). Our experiments test PPO on a collection of benchmark tasks, including simulated robotic locomotion and Atari game playing, and we show that PPO outperforms other online policy gradient methods, and overall strikes a favorable balance between sample complexity, simplicity, and wall-time.",
  },
  {
    external_id: "1312.5602",
    title: "Playing Atari with Deep Reinforcement Learning",
    authors: ["Volodymyr Mnih","Koray Kavukcuoglu","David Silver","Alex Graves","Ioannis Antonoglou","Daan Wierstra","Martin Riedmiller"],
    published: "2013-12-19",
    year: 2013,
    abstract: "We present the first deep learning model to successfully learn control policies directly from high-dimensional sensory input using reinforcement learning. The model is a convolutional neural network, trained with a variant of Q-learning, whose input is raw pixels and whose output is a value function estimating future rewards. We apply our method to seven Atari 2600 games from the Arcade Learning Environment, with no adjustment of the architecture or learning algorithm. We find that it outperforms all previous approaches on six of the games and surpasses a human expert on three of them.",
  },
  {
    external_id: "1406.2661",
    title: "Generative Adversarial Networks",
    authors: ["Ian J. Goodfellow","Jean Pouget-Abadie","Mehdi Mirza","Bing Xu","David Warde-Farley","Sherjil Ozair","Aaron Courville","Yoshua Bengio"],
    published: "2014-06-10",
    year: 2014,
    abstract: "We propose a new framework for estimating generative models via an adversarial process, in which we simultaneously train two models: a generative model G that captures the data distribution, and a discriminative model D that estimates the probability that a sample came from the training data rather than G. The training procedure for G is to maximize the probability of D making a mistake. This framework corresponds to a minimax two-player game. In the space of arbitrary functions G and D, a unique solution exists, with G recovering the training data distribution and D equal to 1/2 everywhere. In the case where G and D are defined by multilayer perceptrons, the entire system can be trained with backpropagation. There is no need for any Markov chains or unrolled approximate inference networks during either training or generation of samples. Experiments demonstrate the potential of the framework through qualitative and quantitative evaluation of the generated samples.",
  },
  {
    external_id: "1706.02216",
    title: "Inductive Representation Learning on Large Graphs",
    authors: ["William L. Hamilton","Rex Ying","Jure Leskovec"],
    published: "2017-06-07",
    year: 2017,
    abstract: "Low-dimensional embeddings of nodes in large graphs have proved extremely useful in a variety of prediction tasks, from content recommendation to identifying protein functions. However, most existing approaches require that all nodes in the graph are present during training of the embeddings; these previous approaches are inherently transductive and do not naturally generalize to unseen nodes. Here we present GraphSAGE, a general, inductive framework that leverages node feature information (e.g., text attributes) to efficiently generate node embeddings for previously unseen data. Instead of training individual embeddings for each node, we learn a function that generates embeddings by sampling and aggregating features from a node's local neighborhood. Our algorithm outperforms strong baselines on three inductive node-classification benchmarks: we classify the category of unseen nodes in evolving information graphs based on citation and Reddit post data, and we show that our algorithm generalizes to completely unseen graphs using a multi-graph dataset of protein-protein interactions.",
  },
  {
    external_id: "1609.02907",
    title: "Semi-Supervised Classification with Graph Convolutional Networks",
    authors: ["Thomas N. Kipf","Max Welling"],
    published: "2016-09-09",
    year: 2016,
    abstract: "We present a scalable approach for semi-supervised learning on graph-structured data that is based on an efficient variant of convolutional neural networks which operate directly on graphs. We motivate the choice of our convolutional architecture via a localized first-order approximation of spectral graph convolutions. Our model scales linearly in the number of graph edges and learns hidden layer representations that encode both local graph structure and features of nodes. In a number of experiments on citation networks and on a knowledge graph dataset we demonstrate that our approach outperforms related methods by a significant margin.",
  },
  {
    external_id: "1412.6980",
    title: "Adam: A Method for Stochastic Optimization",
    authors: ["Diederik P. Kingma","Jimmy Ba"],
    published: "2014-12-22",
    year: 2014,
    abstract: "We introduce Adam, an algorithm for first-order gradient-based optimization of stochastic objective functions, based on adaptive estimates of lower-order moments. The method is straightforward to implement, is computationally efficient, has little memory requirements, is invariant to diagonal rescaling of the gradients, and is well suited for problems that are large in terms of data and/or parameters. The method is also appropriate for non-stationary objectives and problems with very noisy and/or sparse gradients. The hyper-parameters have intuitive interpretations and typically require little tuning. Some connections to related algorithms, on which Adam was inspired, are discussed. We also analyze the theoretical convergence properties of the algorithm and provide a regret bound on the convergence rate that is comparable to the best known results under the online convex optimization framework. Empirical results demonstrate that Adam works well in practice and compares favorably to other stochastic optimization methods. Finally, we discuss AdaMax, a variant of Adam based on the infinity norm.",
  },
  {
    external_id: "1712.01815",
    title: "Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm",
    authors: ["David Silver","Thomas Hubert","Julian Schrittwieser","Ioannis Antonoglou","Matthew Lai","Arthur Guez","Marc Lanctot","Laurent Sifre","Dharshan Kumaran","Thore Graepel","Timothy Lillicrap","Karen Simonyan","Demis Hassabis"],
    published: "2017-12-05",
    year: 2017,
    abstract: "The game of chess is the most widely-studied domain in the history of artificial intelligence. The strongest programs are based on a combination of sophisticated search techniques, domain-specific adaptations, and handcrafted evaluation functions that have been refined by human experts over several decades. In contrast, the AlphaGo Zero program recently achieved superhuman performance in the game of Go, by tabula rasa reinforcement learning from games of self-play. In this paper, we generalise this approach into a single AlphaZero algorithm that can achieve, tabula rasa, superhuman performance in many challenging domains. Starting from random play, and given no domain knowledge except the game rules, AlphaZero achieved within 24 hours a superhuman level of play in the games of chess and shogi (Japanese chess) as well as Go, and convincingly defeated a world-champion program in each case.",
  },
]
