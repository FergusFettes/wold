## 3. How to read a rule

**Every rule and number that shapes a result has a record.** The record gives the rule's name, its equation, its numbers, where they come from and how well they are known. The names are the same in this text, in the tables of Appendices A and B and in the code, and an automatic test fails if a number in the code has no record. Each rule and number has one of five marks.

| Mark | Meaning |
|---|---|
| *measured* | fitted here, to data that is named |
| *fitted* | chosen after comparing model results with observations on the development set |
| *published* | taken unchanged from a source |
| *adapted* | taken from a source and changed for use here; the record says how |
| *prior*, in the text "assumed" | no source: our own guess |

{{count}}

**So close to half of wold is assumed.** Chapter 11 looks at which of those assumptions matter. By chapter:

{{assumed}}

**The record also says how each source was read.** *Source*: we read the passage itself. *Secondhand*: we read it as quoted in another work, and the text says so. *Unread*: we saw only an abstract or a search result. *Own*: our own rule or fit. *Standard*: found in any textbook. *Data*: a data set, not a claim. Relying on sources known only at second hand is a weakness in itself (`GAP 18`). Some rules were carried over from landsim, an earlier landscape model by the same author. A landsim rule with no source of its own counts as assumed.

**Rules can be default, optional or off.** A *default* rule runs unless told otherwise. An *optional* rule has to be asked for by its name; it is either unproven or needs something else to go with it. A rule that is *off* failed a test, or made something worse. It is kept so that anyone can try it again (chapter 13).

**How rules were tested.** Before a rule was made, the places with measurements were divided at random:

- the **development set**, on which rules may be fitted and compared;
- the **test set**, scored only when a rule is finished, with the pass mark and the expected result written down first;
- where there are enough places, a **sealed set** that no one has opened.

The code and the experiment records call these the building, test and sealed parts.

**Each time a test set is scored, it becomes weaker evidence.** The first scoring is the fairest. After it, whoever changes the rule has seen the result, so a later pass proves less. Chapter 10 therefore gives, beside each score, how often its test set had been scored before and what was changed afterward. Some data describe what a run through time should end with, such as today's peat, soil depth and river silt. Those runs never read such data.

**Pass marks were set before scoring.** A score that misses its mark is a fail, however near it comes. Most scores are shown beside the score of the *simplest rule*: one number for every place, the commonest class, or chance. A rule that does not beat it is not worth having, whether or not it passes.

**In the equations** symbols are explained under each. Water is in mm over the ground it lies on, heights are in m, flow is in m³/s, and months are numbered 1 to 12 from January. "Wrong by a factor of 1.3" means 1.3 times too high or too low. Where a typical value is given, it is the median unless the text says otherwise.

`GAP` followed by a number points to a list of known holes, given at the end of chapter 12.
