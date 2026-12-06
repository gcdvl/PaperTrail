### Item 1
Paper: lora.pdf
Question: Under the same trainable-parameter budget on GPT-3, which pair of attention weight matrices works best?

Answerable (Y/N): Y
Page (1-based): 10
Evidence phrase (4-25 words, copied from the PDF): Table 5: Validation accuracy on WikiSQL and MultiNLI after applying LoRA to different types of
attention weights in GPT-3, given the same number of trainable parameters. Adapting both Wq and
Wv gives the best performance overall. We find the standard deviation across random seeds to be
consistent for a given dataset, which we report in the first column

### Item 2
Paper: dlrm.pdf
Question: What concern about sharing a real dataset motivates generating synthetic categorical indices from distributions?

Answerable (Y/N): Y
Page (1-based): 6
Evidence phrase (4-25 words, copied from the PDF): There are many reasons to support custom generation of indices corresponding to categorical features.
For instance, if our application uses a particular data set, but we would not like to share it for privacy
purposes, then we may choose to express the categorical features through distributions

### Item 3
Paper: dlrm.pdf
Question: For the sample model with 8 categorical and 512 continuous features run in Caffe2, how long did it take on a CPU versus a GPU?

Answerable (Y/N): Y
Page (1-based): 8
Evidence phrase (4-25 words, copied from the PDF): This model implementation in Caffe2 runs in around 256 seconds on the GPU, with profiling of individual operators shown in Fig. 6. As expected, the majority of time is spent performing embedding lookups and fully connected layers. On the CPU, fully connected layers take a significant portion of the computation, while on the GPU they are almost negligible.

### Item 4
Paper: lora.pdf
Question: Why does LoRA add extra inference latency compared with a fully fine-tuned model?

Answerable (Y/N): N
Page (1-based): 
Evidence phrase (4-25 words, copied from the PDF): 

### Item 5
Paper: ddpm.pdf
Question: What FID did the class-conditional BigGAN model reach on CIFAR10 in the paper's comparison table?

Answerable (Y/N): Y
Page (1-based): 5
Evidence phrase (4-25 words, copied from the PDF): Model IS FID NLLTest(Train)
Conditional
EBM[11] 8.30 37.9
JEM[17] 8.76 38.4
BigGAN[3] 9.22 14.73

### Item 6
Paper: creatine.pdf
Question: About how many minutes after swallowing monohydrate does plasma concentration reach its highest point?

Answerable (Y/N): Y
Page (1-based): 4
Evidence phrase (4-25 words, copied from the PDF): Plasma
levels of creatine typically peak at about 60 min after
oral ingestion of creatine monohydrate [7].

### Item 7
Paper: dlrm.pdf
Question: Which deep learning frameworks does the released DLRM code support?

Answerable (Y/N): N
Page (1-based): 
Evidence phrase (4-25 words, copied from the PDF): 

### Item 8
Paper: ddpm.pdf
Question: Why do the authors fix the chain length at 1000 for every experiment?

Answerable (Y/N): N
Page (1-based): 
Evidence phrase (4-25 words, copied from the PDF): 

### Item 9
Paper: rag.pdf
Question: What was the average inference latency per query for RAG?

Answerable (Y/N): N
Page (1-based): 
Evidence phrase (4-25 words, copied from the PDF): 

### Item 10
Paper: ddpm.pdf
Question: In progressive generation, which kind of image content is produced early and which late?

Answerable (Y/N): Y
Page (1-based): 7
Evidence phrase (4-25 words, copied from the PDF):  Large scale image features
appear first and details appear last.

### Item 11
Paper: ddpm.pdf
Question: What happens if the reverse-process variances are learned instead of fixed?

Answerable (Y/N): Y
Page (1-based): 6
Evidence phrase (4-25 words, copied from the PDF): We also see that learning reverse process variances (by incorporating a parameterized
diagonal Σθ(xt) into the variational bound) leads to unstable training and poorer sample quality
compared to fixed variances.

### Item 12
Paper: ddpm.pdf
Question: How are the divergence terms of the improved training bound evaluated, and what do they replace?

Answerable (Y/N): N
Page (1-based): 
Evidence phrase (4-25 words, copied from the PDF): 

### Item 13
Paper: dlrm.pdf
Question: How many GPUs, and which model, were in the Big Basin server used for the experiments?

Answerable (Y/N): Y
Page (1-based): 7
Evidence phrase (4-25 words, copied from the PDF): The experiments are performed on
the Big Basin platform with Dual Socket Intel Xeon 6138 CPU
@2.00GHzand eight Nvidia Tesla V100 16GB GPUs, publicly
available through the Open Compute Project9, shown in Fig. 4.

### Item 14
Paper: ddpm.pdf
Question: What Inception score did the model obtain on LSUN Bedroom?

Answerable (Y/N): N
Page (1-based): 
Evidence phrase (4-25 words, copied from the PDF): 

### Item 15
Paper: rag.pdf
Question: How does the Jeopardy quiz format work, as described for the generation task?

Answerable (Y/N): Y
Page (1-based): 5
Evidence phrase (4-25 words, copied from the PDF): Rather than use questions from standard open-domain QA tasks, which typically consist
of short, simple questions, we propose the more demanding task of generating Jeopardy questions.
Jeopardy is an unusual format that consists of trying to guess an entity from a fact about that entity.
For example, “The World Cup” is the answer to the question “In 1986 Mexico scored as the first
country to host this international sports competition twice.”

### Item 16
Paper: rag.pdf
Question: Into what kind of pieces is each Wikipedia article cut, and how many pieces does the whole collection contain?

Answerable (Y/N): Y
Page (1-based): 4
Evidence phrase (4-25 words, copied from the PDF):  Each Wikipedia article is split into disjoint
100-word chunks, to make a total of 21M documents.

### Item 17
Paper: lora.pdf
Question: How many parameters do the two RoBERTa model sizes in the GLUE experiments have?

Answerable (Y/N): Y
Page (1-based): 6
Evidence phrase (4-25 words, copied from the PDF): Table

### Item 18
Paper: ddpm.pdf
Question: What FID does the CIFAR10 model get when measured against the held-out split instead of the training images?

Answerable (Y/N): N
Page (1-based): 
Evidence phrase (4-25 words, copied from the PDF): 

### Item 19
Paper: dlrm.pdf
Question: What learning rate did the authors use for SGD and Adagrad when training DLRM on the Criteo Ad Kaggle data?

Answerable (Y/N): N
Page (1-based): 
Evidence phrase (4-25 words, copied from the PDF): 

### Item 20
Paper: lora.pdf
Question: What dropout probability was used when adapting GPT-3 175B?

Answerable (Y/N): N
Page (1-based): 
Evidence phrase (4-25 words, copied from the PDF): 

### Item 21
Paper: lora.pdf
Question: How many documents does RAG retrieve per query when answering Natural Questions?

Answerable (Y/N): N
Page (1-based): 
Evidence phrase (4-25 words, copied from the PDF): 

### Item 22
Paper: ddpm.pdf
Question: Why can the term comparing the final noisy sample with the prior be dropped from training?

Answerable (Y/N): N
Page (1-based): 
Evidence phrase (4-25 words, copied from the PDF): 
