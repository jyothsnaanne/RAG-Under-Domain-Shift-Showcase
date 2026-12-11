# Error examples (4 per category, random, seed 42)


## `exp1__rag__train-squad__test-covidqa__bm25`


### retrieval_miss (67)

- **Q:** What is the conclusion of this report?
  - gold: More studies are needed to explore this possibility and resolve the natural origin of SARS-CoV-2. We should emphasize that, although SARS-CoV-2 shows no evidenc
  - pred: Our results suggest that enhancing CC10 expression by an immunotherapeutic approach might be an effective treatment for FH.
  - token F1 9, BERTScore 8, qtype what
- **Q:** What was the conclusion of this study?
  - gold:  patchouli alcohol possesses anti-influenza A (H2N2) virus activity
  - pred: The RT-LAMP isothermal amplification method used in conjunction with a chemical heating device provides a portable, rapid and robust NAAT platform that has the 
  - token F1 0, BERTScore -9, qtype what
- **Q:** In how many days do the symptoms arise?
  - gold: 4-7 
  - pred: five to six days
  - token F1 0, BERTScore 12, qtype how
- **Q:** What is CHIKV?
  - gold: an arthropod-borne virus (arbovirus
  - pred: CHIKV
  - token F1 0, BERTScore -21, qtype what

### abstained (0)


### semantically_close (3)

- **Q:** How many influenza-related deaths are reported each year?
  - gold: over 250 000
  - pred: over 250,000
  - token F1 40, BERTScore 83, qtype how
- **Q:** What has CRISPR/Cas antiviral immune system of prokaryotes been repurposed as?
  - gold: as a revolutionary gene-editing biotechnology in plants and animals.
  - pred: gene-editing biotechnology
  - token F1 40, BERTScore 62, qtype what
- **Q:** Approximately what percentage of MERS cases were fatal in  KSA?
  - gold: 21 %
  - pred: 43%
  - token F1 0, BERTScore 62, qtype what

### too_long (20)

- **Q:** What the animal vector reservoir for Hantaan virus?
  - gold: rodents
  - pred: striped field mouse Apodemus agrarius
  - token F1 0, BERTScore -49, qtype what
- **Q:** What is the underlying premise for many of these studies?
  - gold:  blunt any pathological response in the host [
  - pred: there are differences between the glycoproteins of -pathogenic‖ hantaviruses relative to viruses in the genus that are dubbed to be -non-pathogenic‖
  - token F1 8, BERTScore -9, qtype what
- **Q:** What is the transmission of MERS-CoV is defined as?
  - gold: intra-familial,
  - pred: sporadic (not sustained), intra-familial, often healthcare associated, inefficient and requiring close and prolonged contact
  - token F1 13, BERTScore 23, qtype what
- **Q:** What did, In the last century,  outbreaks of viral-related diseases that have emerged or re-emerged, involve?
  - gold: arenaviruses and dengue viruses
  - pred: arenaviruses and dengue viruses, and more recently, hantaviruses, and the expansion of the geographic range of West Nile virus
  - token F1 38, BERTScore 55, qtype what

### too_short (94)

- **Q:** Does C-C chemokine receptor type 5 (CCR5) affect the transmission of HIV-1?
  - gold: Genetic variants in CCR5 have been shown to influence vertical transmission of HIV-1. CCR5 promoter variants resulting in higher expression of the receptor were
  - pred: Yes
  - token F1 0, BERTScore -29, qtype other
- **Q:** Which new genus was the virus later found to represent?
  - gold: Hantavirus of the family Bunyaviridae
  - pred: Hantavirus
  - token F1 40, BERTScore 50, qtype which
- **Q:** What are the most common DNA-based techniques for detecting viruses?
  - gold: 1. Universal primer-PCR [41] ; 2. Random priming-based PCR [42] ; 3. Virus Discovery cDNA, Amplified Fragment Length Polymorphism (VIDISCA) [43] ; and 4. Sequen
  - pred: Universal primer-PCR, Random priming-based PCR, VIDISCA, and SISPA
  - token F1 47, BERTScore 29, qtype what
- **Q:** What does Chikungunya cause?
  - gold:  fever disease, headache, rash, nausea, vomiting, myalgia, and arthralgia
  - pred: Chikungunya fever
  - token F1 18, BERTScore -13, qtype what

### wrong_answer (35)

- **Q:** What is another  case in point?
  - gold: the ancient lineage of nucleocytosolic large DNA viruses (NCLDVs)
  - pred: CRISPR/Cas antiviral immune system of prokaryotes
  - token F1 14, BERTScore -14, qtype what
- **Q:** What is Tamiflu?
  - gold: NA inhibitor
  - pred: oseltamivir
  - token F1 0, BERTScore -54, qtype what
- **Q:** As an RNA-binding protein that engages the hairpin termini of the genomic segments, what does the N-protein of hantavirus do?
  - gold:  helps to render viral replication a closed process within the cytoplasm
  - pred: limits the access of the RNA to host nucleases
  - token F1 12, BERTScore 19, qtype what
- **Q:** What is the summary of this report?
  - gold: 2019-nCoV is a novel lineage B Betacoronavirus closely related to bat SARS-related coronaviruses. It also has unique genomic features which deserves further inv
  - pred: In summary, our data are consistent with a model in which the regulation of the major clostridial toxins in C. difficile is not positively affected by Spo0A, in
  - token F1 17, BERTScore -7, qtype what

## `exp1__extractive__train-squad__test-covidqa__bm25`


### retrieval_miss (69)

- **Q:** How does MARS-COV differ from SARS-COV?
  - gold: MERS-CoV has a broader tropism, grows more rapidly in vitro, more rapidly induces cytopathogenic change, triggers distinct transcriptional responses, makes use 
  - pred: greater than 1,100 nt differences
  - token F1 0, BERTScore -20, qtype how
- **Q:** What enzymes are involved with phosphorylation?
  - gold: tyrosine phosphatases, serine/threonine phosphatases, and dual-specificity phosphatases (DUSPs)
  - pred: H5N1-upregulated genes
  - token F1 0, BERTScore -7, qtype what
- **Q:** What is a recent discovery?
  - gold: Bat is believed to harbor many more viruses than we ever thought as a reservoir host or even a susceptible host 
  - pred: new viruses or virus genomes from bat
  - token F1 23, BERTScore 10, qtype what
- **Q:** In how many days do the symptoms arise?
  - gold: 4-7 
  - pred: 2-3 weeks
  - token F1 0, BERTScore 30, qtype how

### abstained (0)


### semantically_close (3)

- **Q:** What percentage of of all reported cases has MERS  reportedly killed in KSA?
  - gold: 42 %
  - pred: 35 %
  - token F1 0, BERTScore 86, qtype what
- **Q:** Approximately what percentage of MERS cases were died outside KSA?
  - gold: 21 %
  - pred: 35 %
  - token F1 0, BERTScore 85, qtype what
- **Q:** Approximately what percentage of MERS cases were fatal in  KSA?
  - gold: 21 %
  - pred: 35 %
  - token F1 0, BERTScore 85, qtype what

### too_long (13)

- **Q:** How do CEACAM1 and CEACAM5 interact?
  - gold: heterophilically
  - pred: homophilically with itself 22 or heterophilically
  - token F1 29, BERTScore 12, qtype how
- **Q:** How is the  the expression of proinflammatory cytokines induced?
  - gold:  through PAMP-PRR interactions and other means
  - pred: to mediate the inflammatory response leading to the formation of granuloma and induction of T-cell mediated immunity
  - token F1 10, BERTScore 1, qtype how
- **Q:** What is fibrinogen-like protein 2 (FgI2)?
  - gold: a pro-coagulant protein
  - pred: a pro-coagulant protein that is substantially induced in macrophages upon viral infection
  - token F1 31, BERTScore 57, qtype what
- **Q:** What did the rumour that the virus was made by humans in the lab, claim?
  - gold: that SARS-CoV-2 has HIV sequence in it and was thus likely generated in the laboratory. I
  - pred: artificially, or intentionally, made by humans in the lab, and this is highlighted in one manuscript submitted to BioRxiv (a manuscript sharing site prior to an
  - token F1 37, BERTScore 36, qtype what

### too_short (147)

- **Q:** How does MERS-CoV spread among people?
  - gold: From intermittent animal-to-human spill-over events
  - pred: sporadically
  - token F1 0, BERTScore -14, qtype how
- **Q:** What do authors consider  in this study?
  - gold:  the features that influence the structure of host population dynamics that may lead to viral outbreaks
  - pred: no conflict of interest
  - token F1 11, BERTScore 3, qtype what
- **Q:** What was reported in  a rebuttal paper led by an HIV-1 virologist Dr. Feng Gao?
  - gold:  they used careful bioinformatics analyses to demonstrate that the original claim of multiple HIV insertions into the SARS-CoV-2 is not HIV-1 specific but rando
  - pred: SARS-CoV-2 has HIV sequence
  - token F1 15, BERTScore 28, qtype what
- **Q:** What is the  the rate of general transmission, even in outbreaks?
  - gold: readily transmit to more than one other human
  - pred: around 3 %
  - token F1 0, BERTScore 1, qtype what

### wrong_answer (37)

- **Q:** What does the N-protein, as an RNA-binding protein, do?
  - gold: engages the hairpin termini of the genomic segments with high affinity
  - pred: limits the access of the RNA to host nucleases
  - token F1 12, BERTScore 21, qtype what
- **Q:** When does the camel calving season?
  - gold: t
  - pred: winter months
  - token F1 0, BERTScore -28, qtype when
- **Q:** What is the specificity with which immunochromatographic tool could detect recombinant MERS-CoV nucleocapsid protein?
  - gold: 100 % 
  - pred: less specific
  - token F1 0, BERTScore 18, qtype what
- **Q:** What enzymes have been reported to be linked with severity of infection and various pathological conditions caused by microorganisms?
  - gold: cysteine proteases
  - pred: Trypanosoma cruzi
  - token F1 0, BERTScore -19, qtype what

## `exp1__rag__train-squad__test-squad__bm25`


### retrieval_miss (27)

- **Q:** What health issue did Tesla suffer?
  - gold: nervous breakdown
  - pred: broken wing and leg
  - token F1 0, BERTScore 8, qtype what
- **Q:** Who did the Mongols give control of Korea?
  - gold: Uighurs
  - pred: Yuan dynasty
  - token F1 0, BERTScore 25, qtype who
- **Q:** Why was the Rhine regulated? 
  - gold: constant flooding
  - pred: I don't know
  - token F1 0, BERTScore 14, qtype why
- **Q:** What type of movement is the Muslim Brotherhood?
  - gold: Islamist
  - pred: Islamic political/religious organization
  - token F1 0, BERTScore 39, qtype what

### abstained (0)


### semantically_close (4)

- **Q:** Very small markets had to wait until what decade to support an ABC affiliate?
  - gold: 1980s
  - pred: 1960s
  - token F1 0, BERTScore 85, qtype what
- **Q:** How many field goals did McManus kick in the game?
  - gold: four
  - pred: 4
  - token F1 0, BERTScore 67, qtype how
- **Q:** What was Temüjin' sister's name?
  - gold: Temülen
  - pred: Temül
  - token F1 0, BERTScore 71, qtype what
- **Q:** When did ABC adopt it's iconic circle logo?
  - gold: 1957
  - pred: 1962
  - token F1 0, BERTScore 87, qtype when

### too_long (15)

- **Q:** What was the general consensus Johnson came to regarding America's progress on going to space and reaching a position of leadership?
  - gold: neither making maximum effort nor achieving results necessary
  - pred: a manned Moon landing was far enough in the future that it was likely the United States was to achieve it first
  - token F1 5, BERTScore 5, qtype what
- **Q:** What are the laws of physics of Galileo, in reference to objest in motion and rest?
  - gold: the same
  - pred: objects retain their velocity unless acted on by a force
  - token F1 0, BERTScore 17, qtype what
- **Q:** How do co-teachers work with each other to fulfill the needs of students?
  - gold: harmoniously
  - pred: Co-teachers work in sync with one another to create a climate of learning.
  - token F1 29, BERTScore 18, qtype how
- **Q:** Which region began to grow and assert itself in the 2000s?
  - gold: Greater Sacramento
  - pred: northern part of the state
  - token F1 0, BERTScore 28, qtype which

### too_short (2)

- **Q:** Developments in which scientists influenced the creation of pharmacology in medieval Islam?
  - gold: botany and chemistry
  - pred: Dioscorides
  - token F1 0, BERTScore -3, qtype which
- **Q:** What were Tesla's mother's special abilities?
  - gold: making home craft tools, mechanical appliances, and the ability to memorize Serbian epic poems
  - pred: memorizing Serbian epic poems
  - token F1 35, BERTScore 32, qtype what

### wrong_answer (14)

- **Q:** How successful was initial effort by Braddock?
  - gold: disaster; he was defeated in the Battle of the Monongahela
  - pred: None succeeded and the main effort by Braddock was a disaster
  - token F1 36, BERTScore 43, qtype how
- **Q:** How much of the Rhine flow does Ijssel carry?
  - gold: one ninth
  - pred: 1/9 of total discharge
  - token F1 0, BERTScore 4, qtype how
- **Q:** Where are international corporations headquartered?
  - gold: University of California, Irvine
  - pred: Orange County
  - token F1 0, BERTScore 23, qtype where
- **Q:** Which of the tributaries in Germany contributes most? 
  - gold: Moselle
  - pred: Mozelle
  - token F1 0, BERTScore 22, qtype which
