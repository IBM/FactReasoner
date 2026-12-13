# Exploratory evidence audit

This ledger includes every detector-flagged control, including findings lost in graph projection, and 50 seeded newly recovered positives (or all if fewer). It is review material, not independent semantic adjudication; dataset labels are unchanged.

## Detector-flagged controls

### cdn-3488771847_7-orig

Dataset: contradoc; source/topic: 3488771847.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Piper describes Bathurst in the story as "a rather stout gentleman, of past middle age."

> However, the real Bathurst was born in 1784, and thus 25 years old at the time of his disappearance.

The normal reading is that Piper’s description portrays the Bathurst whose disappearance the passage recounts. On that inferred alignment, being past middle age conflicts with being 25. The text does not explicitly date the description to the moment of disappearance, so the conflict is contextual rather than logical.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: Piper’s description portrays the disappearing Bathurst at approximately the time of his disappearance.

### cdn-3488771851_4-orig

Dataset: contradoc; source/topic: 3488771851.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Pablo eventually gets the operation that gives him his sight.

> Teodoro GolfĂ­n, the eye doctor who cured Pedro.

The narrative normally reads these as accounts of the same sight-restoring treatment, but names its patient Pablo in one span and Pedro in the other. Treating them as separate cures would require an additional patient and treatment that the text does not establish.

Projection: bridge_rejected; joint verdict: none.

Span assumptions: The references to restored sight and the doctor's cure describe the same treatment.; Pablo and Pedro denote different people if both names are taken literally.

Full-sentence verification: **compatible**. The first span says Pablo regains his sight; the second describes Teodoro as having cured Pedro. Neither says Teodoro treated only Pedro or that Pablo was not cured.

### cdn-3489825774_7-orig

Dataset: contradoc; source/topic: 3489825774.

Original graph flagged: True. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> He had told investigators that he had tussled with Scott over his Taser and that he feared for his safety.

> "Mr. Scott never tried to fight," Santana said.

The accounts normally refer to the same pre-shooting encounter. A tussle over Slager’s Taser ordinarily implies that Scott participated in a physical contest, whereas Santana denies that Scott tried to fight. The conflict depends on that reading of “tussled”; a physical struggle in which Scott was trying only to get away is possible, but the text does not establish it.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The reported tussle and Santana’s denial concern the same pre-shooting encounter.; Tussling over Slager’s Taser, as Slager described it, involved Scott trying to fight rather than merely trying to escape.

### cdn-3489825776_9-orig

Dataset: contradoc; source/topic: 3489825776.

Original graph flagged: True. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Paris Match and Bild reported that the video was recovered from a phone at the wreckage site.

> Cell phones have been collected at the site, he said, but that they "hadn't been exploited yet."

The normal reading puts the phone reportedly used to recover the video among the collected phones. Recovering a video from it would count as exploiting it, contrary to Menichini’s account. The text does not explicitly establish that the phone was among those he meant.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The phone reportedly used to recover the video was among the cell phones Menichini described as collected at the site.; Recovering a video from that phone counts as exploiting it.

### cdn-3503017441_1-orig

Dataset: contradoc; source/topic: 3503017441.

Original graph flagged: True. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> WASP - 44 is a G - type star in constellation Cetus without any planets in orbit.

> There is one known planet in the orbit of WASP - 44 : WASP - 44b.

The claims concern planets orbiting the same star. A known orbiting planet cannot coexist with a claim that no planets orbit it.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Both present-tense claims concern planets orbiting WASP-44. A known planet in orbit cannot coexist with no planets in orbit.

### cdn-3503017442_9-orig

Dataset: contradoc; source/topic: 3503017442.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> The storm soon moved out to sea as a Category 2 - equivalent hurricane on the Saffir – Simpson hurricane wind scale , persisting off of New England before dissipating south of Nova Scotia on 25 August as a markedly weaker storm.

> While offshore New England , the gale featured a swath of winds 90 mi ( 150 km ) wide , and was last observed just south of Nova Scotia on 25 August slightly weaker , with sustained winds of 75 mph ( 120 km / h ).

Both spans describe the hurricane's weakened state south of Nova Scotia on 25 August. “Markedly weaker” and “slightly weaker” give opposing characterizations of the degree of weakening. Dissipating that day and being last observed that day are not themselves in conflict.

Projection: accepted; joint verdict: logical_incompatibility.

### cdn-3503017461_7-orig

Dataset: contradoc; source/topic: 3503017461.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Entry for the match , which took place from 17 to 19 August was one shilling

> the game , like the three first - class matches at the ground before it , was completed in two days , rather than the scheduled three.

The normal reading gives the 1935 match a three-day date span in one account but says it was completed in two days in the other. They could coexist if a day within 17–19 August had no play, but the text supplies no such interruption for that match.

Projection: bridge_rejected; joint verdict: none.

Span assumptions: The 1935 match is one of the three first-class matches preceding the 1938 match.; Absent an unreported day without play, a match said to have taken place from 17 to 19 August was not completed in two days.

Full-sentence verification: **compatible**. The three preceding matches include the 1935 Surrey match. Its 17–19 August date range can describe the three-day fixture without asserting three days of play. The later passage explicitly distinguishes completion in two days from the scheduled three.

### cdn-news_train_107-orig

Dataset: contradoc; source/topic: neg-news_train_107.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Scottish Premier League leaders Celtic suffered another setback in their bid for a third successive title after being held 1-1 by managerless Hibernian on Saturday.

> The victory lifted the visitors up into fifth place, while Celtic have taken just six points from the last five games.

The article describes the Saturday Celtic–Hibernian match as a 1-1 draw, then calls its result a victory for the visitors. A draw cannot also be a victory for Hibernian in that match.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. The visitors are Hibernian, and “The victory” refers to the Saturday match against Celtic described immediately before it. Hibernian cannot both draw and win that match.

### cdn-news_train_124-orig

Dataset: contradoc; source/topic: neg-news_train_124.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Brendon Pelser said he saw pure terror in the faces of his fellow passengers after an engine fell from a wing as it took off from Cape Town, South Africa, Wednesday.

> The jet had only been in the air about 10 minutes before the engine fell.

The references to the engine falling describe the same event. One span places the fall during takeoff; the other places it about 10 minutes after the jet became airborne.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Both spans refer to the engine falling from this flight. The first places the fall during takeoff; the second places it about 10 minutes after the jet was airborne. The surrounding account distinguishes an engine problem as the nose wheel lifted from the later fall, but that does not reconcile the two stated times for the fall.

### cdn-news_train_131-orig

Dataset: contradoc; source/topic: neg-news_train_131.

Original graph flagged: True. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> And so, Ron Luce, the 46-year-old founder of the organization, has waged a modern-day crusade against "purveyors of popular culture," whom he has condemned as "the enemy."

> "These people think that our war is against other people. They think that our war is against man. And our war isn't. Our war's against ... the pain in teenagers' hearts, like depression, alcoholism. Those things that -- that are, like, tearing our teenagers apart," she said.

On the normal reading that Luce’s crusade and Peterson’s “our war” describe the same movement’s campaign, one account directs it against people and the other denies that it is against people. That shared-campaign reading is inferred, not explicitly established; Luce’s personal campaign and Peterson’s account of BattleCry’s war could be distinct, but the text does not establish that distinction.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: Luce’s crusade against purveyors and the BattleCry war Peterson describes are the same movement campaign.

### cdn-news_train_134-orig

Dataset: contradoc; source/topic: neg-news_train_134.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> (JD): Is Wall Street, or for that matter, London or any other financial center ready for a woman -- for example in your case, 1.4 trillion dollars of assets...

> (SK): 1.8 Thank you...

Krawcheck’s immediate correction addresses JD’s figure for the same assets. The two amounts cannot both be accurate for that figure, though JD’s statement and her correction can both have occurred.

Projection: same_atom; joint verdict: none.

### cdn-news_train_150-orig

Dataset: contradoc; source/topic: neg-news_train_150.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Emirates: 47

> Emirates: 8

Both entries appear as unqualified counts for Emirates in one customer orders list. On the normal reading that each entry reports that customer’s order count, the values conflict. Reading them as separate batches would require a distinction the text does not provide.

Projection: same_atom; joint verdict: none.

Span assumptions: The two unqualified Emirates entries in the same customer orders list report the same customer order count, rather than separate batches.

### cdn-news_train_154-orig

Dataset: contradoc; source/topic: neg-news_train_154.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> According to Georgia Attorney General Thurbert Baker, prosecutors in Douglas County, Georgia, offered Wilson a plea deal that would have reduced his sentence, possibly to time served, and would have eventually removed the conviction and sex offender status from his record.

> Defense attorney B.J. Bernstein said in June that Wilson rejected the deal because he didn't want to plead guilty to a felony with a 15-year sentence.

“The deal” explicitly refers to the plea offer Baker describes. Wilson’s existing sentence was 10 years, so a 15-year sentence would not reduce its length. The accounts conflict on the proposed sentence, not on whether a guilty plea could eventually be removed from his record.

Projection: unmapped_or_cross_atom; joint verdict: none.

### cdn-news_train_160-orig

Dataset: contradoc; source/topic: neg-news_train_160.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Controversy remains, however, over who's responsible for putting the cheese in cheesesteak. Pat's claims it was the first to do so (in 1951)

> across-the-street rival Joe Vento of Geno's Steaks (opened 1966) insists he added the finishing touches.

The passage presents these as rival claims about who originated the addition of cheese. On that reading, Pat's claim to being first conflicts with Vento's claim to that credit. The conflict depends on reading “added the finishing touches” as a claim of origination, rather than a claim that he added cheese to a later sandwich.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: Vento's claim to have added the finishing touches claims credit for originating the cheese addition, rather than merely adding cheese to a later cheesesteak.

### cdn-news_train_165-orig

Dataset: contradoc; source/topic: neg-news_train_165.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Cassidy was one of three Philadelphia police officers shot in a four-day period last week.

> Mariano Santiago was shot in the shoulder late last Tuesday as he approached a vehicle. He is in fair condition. Officer Sandra VanHinkle was shot early last Sunday and is out of the hospital and doing well, police say.

The adjacent sentences normally identify Santiago and VanHinkle as the other two officers in Cassidy’s four-day group. On the ordinary reading that last Sunday followed last Tuesday, their shootings are more than four days apart, so they cannot both fall within that period. Reading “last Sunday” as the Sunday before Tuesday could reconcile the dates, but the text does not establish that reading.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: Santiago and VanHinkle are the other two officers in Cassidy’s stated group of three.; “Last Sunday” refers to the Sunday following “last Tuesday.”

### cdn-news_train_180-orig

Dataset: contradoc; source/topic: neg-news_train_180.

Original graph flagged: True. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Raymond Soeoth, pictured here with his wife, says he was injected with drugs by ICE agents against his will.

> "Department of Homeland Security law enforcement personnel may not and do not prescribe or administer medication to detainees," the ICE statement said.

ICE’s statement is a general denial of administration by DHS law enforcement personnel. ICE agents, as described in Soeoth’s allegation, fall within that category, so the statement rules out the injection he reports. ICE’s refusal to address specific allegations does not narrow its categorical statement.

Projection: accepted; joint verdict: logical_incompatibility.

**Finding 2: logical_incompatibility**

> In the records, the government says he was injected with the drug after he said he would kill himself if deported

> a remark Soeoth denies ever making

The accounts directly disagree about whether Soeoth made the reported remark. The fact that the government and Soeoth give different accounts does not resolve that disagreement about the utterance.

Projection: same_atom; joint verdict: none.

**Finding 3: logical_incompatibility**

> the government says he was injected with the drug after he said he would kill himself if deported

> a remark Soeoth denies ever making.

The accounts disagree about whether Soeoth made the same alleged remark. The government’s assertion and Soeoth’s denial can both have been reported, but their accounts of the remark cannot both be accurate.

Projection: same_atom; joint verdict: none.

### cdn-news_train_2-orig

Dataset: contradoc; source/topic: neg-news_train_2.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Leifman says in 1955 there were more than half a million people in state mental hospitals, and today that number has been reduced 90 percent

> 40,000 to 50,000 people are in mental hospitals.

A 90 percent reduction from more than 500,000 leaves more than 50,000 people in state mental hospitals. That exceeds the stated upper bound of 50,000 people in mental hospitals overall.

Projection: same_atom; joint verdict: none.

### cdn-news_train_33-orig

Dataset: contradoc; source/topic: neg-news_train_33.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> According to Rolling Stone, "Lola" was inspired by Candy Darling, a member of Andy Warhol's entourage, whom Ray Davies briefly (and cluelessly) dated.

> But, in the Kinks' official biography, Davies tells a different story. He says "Lola" was written after the band's manager spent a very drunken night dancing with a woman whose five o'clock shadow was apparently obvious to everyone but him.

The passage presents these as competing accounts of what inspired "Lola." Neither statement expressly rules out multiple influences, but reading the manager's encounter as an additional influence would require a premise the text does not supply.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: The two accounts are intended to identify the same song's principal inspiration as alternatives, rather than describe separate contributing influences.

**Finding 2: contextual_incompatibility**

> According to Rolling Stone, "Lola" was inspired by Candy Darling, a member of Andy Warhol's entourage, whom Ray Davies briefly (and cluelessly) dated.

> He says "Lola" was written after the band's manager spent a very drunken night dancing with a woman whose five o'clock shadow was apparently obvious to everyone but him.

The text presents these as different answers to who inspired "Lola." On the normal reading, they are competing accounts of the song's origin, though neither quoted claim expressly rules out the other incident.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two accounts describe the same primary inspiration for "Lola," rather than separate contributing experiences.; The woman in the manager's account is not Candy Darling.

Full-sentence verification: **contextual_incompatibility**. The surrounding text presents these as different stories answering which person inspired the same song. On that normal reading, they give competing accounts of its origin. The conflict is contextual, not logical: the text does not establish that the manager's dance partner was not Candy Darling, or that the song could have had only one influence.

Sentence assumptions: The two stories are intended as alternative accounts of the song's principal inspiration.; The woman in Davies's account is not Candy Darling.

### cdn-news_train_59-orig

Dataset: contradoc; source/topic: neg-news_train_59.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> goals in the first and last minutes gave them a pulsating 2-1 victory at Hampden Park

> Italy enjoyed the best possible start by taking the lead after just 70 seconds.

Both spans describe Italy's opening goal in the same match. Seventy seconds is beyond the first minute, so the stated times conflict.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. The opening goal is described as occurring both in the first minute and after 70 seconds. Seventy seconds falls in the second minute, so those timings cannot both be accurate for the same goal.

### cdn-news_train_88-orig

Dataset: contradoc; source/topic: neg-news_train_88.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Dutch international Ruud van Nistelrooy, the league's top-scorer last season, scored on 72 minutes

> Van Nistelrooy scored in the final quarter hour

The accounts describe the same goal in Real Madrid’s 2–0 win. The 72nd minute is before the final quarter hour of a 90-minute match, which begins at the 75th minute.

Projection: accepted; joint verdict: contextual_incompatibility.

Full-sentence verification: **contextual_incompatibility**. The parallel descriptions normally refer to the same goal. The 72nd minute is before the final quarter hour of a 90-minute match, so the reported times conflict on that reading.

Sentence assumptions: The two descriptions of Van Nistelrooy scoring before Higuain refer to the same goal.

### cdn-news_train_91-orig

Dataset: contradoc; source/topic: neg-news_train_91.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Democrats also added $3.7 billion to what the president budgeted for veterans programs.

> The current funding level "is still below the $3.9 billion extra that we passed," said Nadeam Elshami, spokesman Pelosi.

The article normally reads both amounts as the extra veterans funding sought by congressional Democrats. On that inferred reading, the same increase cannot be both $3.7 billion and $3.9 billion. The text does not establish an intervening change or a distinct increase, but it does not explicitly identify the two amounts as the same either.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The $3.7 billion addition and the $3.9 billion extra passed refer to the same proposed increase in veterans funding.

### cdn-news_train_96-orig

Dataset: contradoc; source/topic: neg-news_train_96.

Original graph flagged: True. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> When asked if prosecutors had made the family aware of Colorado's witness protection program, the witness in the Reynolds case said, "All they told us was maybe we should move."

> "I'm pretty sure I told one of them -- either him or his wife -- about the program. I can't remember if I gave them all the details." the prosecutor assigned to the case, who didn't want to be named, told CNN.

On the normal reading, both accounts concern what prosecutors disclosed to the witness’s family in the Reynolds case. The witness’s account excludes a disclosure about the program, while the prosecutor tentatively recalls making one. The prosecutor’s uncertainty means this does not establish what was actually said.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: The prosecutor’s recollection and the witness’s account cover the same disclosures to the witness or his wife.

### cdn-story_train_3238-orig

Dataset: contradoc; source/topic: neg-story_train_3238.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Hades is a place in the world not regularly finished; a subterraneous region, wherein the light of this world does not shine; from which circumstance, that in this region the light does not shine, it cannot be but there must be in it perpetual darkness.

> both the just and unjust dead are confined in other, separate portions of Hades; all go through a gate guarded by "an archangel with an host", with the just being guided to the right hand toward a region of light called the Bosom of Abraham.

The first claim places Hades in perpetual darkness; the second places a region of light within Hades. The possibility that this world’s light does not reach Hades does not reconcile the unqualified claim of perpetual darkness with a region of light there.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. The absence of this world's light could coexist with a different source of light, but the claim of perpetual darkness throughout Hades conflicts with a region of light within it.

**Finding 2: logical_incompatibility**

> Hades is a place in the world not regularly finished; a subterraneous region, wherein the light of this world does not shine; from which circumstance, that in this region the light does not shine, it cannot be but there must be in it perpetual darkness.

> the just being guided to the right hand toward a region of light called the Bosom of Abraham.

The surrounding text places the just in a portion of Hades. A region of light within Hades conflicts with the unqualified claim that there is perpetual darkness in Hades; the absence of this world's light alone would not create that conflict.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. The absence of this world's light could coexist with a different source of light, but the claim of perpetual darkness throughout Hades conflicts with a region of light within it.

### cdn-story_train_3525-orig

Dataset: contradoc; source/topic: neg-story_train_3525.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> The story starts in 1784, before the French revolution.

> The story picks up ten years later, and Citizen Déroulède, though no longer rich, is a lawyer popular with the people and is allowed to go his own way, for Marat has said of him "Il n'est pas dangereux". He leads a quiet life, living alone with his mother and his orphaned cousin Anne Mie in the Rue Ecole de Médecine.
> At 6 pm on August 19, 1793, Juliette Marny walks into the Rue Ecole de Médecine

If the dated scene belongs to the portion where the story picks up, ten years after a start in 1784 would fall in 1794, not August 1793. The text does not explicitly equate the pick-up with that scene, so the conflict depends on their normal narrative alignment and on reading “ten years” as a precise interval.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: The August 19, 1793 scene belongs to the portion described as picking up ten years after the start.; “Ten years later” denotes a precise interval rather than a rounded one.

### cdn-story_train_4234-orig

Dataset: contradoc; source/topic: neg-story_train_4234.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> She roots out any potential opposition by ordering regular witch hunts and murdering without trial all those identified as traitors.

> When she singles out Umbopa for this fate, it takes all Quatermain's skill to save his life.

“This fate” explicitly links Umbopa to the treatment described in the preceding sentence. The categorical claim that all those singled out as traitors are murdered conflicts with the account that Umbopa is saved.

Projection: accepted; joint verdict: logical_incompatibility.

### cdn-story_train_4824-orig

Dataset: contradoc; source/topic: neg-story_train_4824.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> After everyone has presented their gifts and feasted at a lavish banquet in Ozma's honor, the Wizard of Oz demonstrates a method of using bubbles as transportation by which to send everyone home.

> Polychrome is finally found by her rainbow family and she is magically lifted into the sky when she climbs back onto her bow.

Polychrome is among the guests, and her ascent onto the bow normally reads as her departure home. On that reading, the account of sending everyone home by bubble conflicts with the described means of her departure. The conflict is contextual rather than logical: the text does not explicitly say that she never also travels by bubble.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: Polychrome's ascent is the homeward departure included in 'everyone.'; That departure does not also involve bubble transportation.

**Finding 2: contextual_incompatibility**

> After everyone has presented their gifts and feasted at a lavish banquet in Ozma's honor, the Wizard of Oz demonstrates a method of using bubbles as transportation by which to send everyone home.

> Dorothy and Toto are finally wished back home to Kansas again by Ozma's use of the Magic Belt.

Dorothy is among the guests, so the normal reading of “everyone” includes her. The accounts then give different means for her final journey home. They could coexist if the bubble demonstration was not used for Dorothy, but that qualification is not supplied by the text.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: “Everyone” includes Dorothy among those to be sent home by bubble transportation.; The two descriptions concern Dorothy’s same final journey home, rather than separate journeys or a combined use of the bubble and belt.

### cdn-story_train_7918-orig

Dataset: contradoc; source/topic: neg-story_train_7918.

Original graph flagged: True. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Married Monica meets Bevis, a young, middle-class man who pursues her

> To salve her conscience, she visits Rhoda and shows her a love letter from Beavis

The account normally reads the letter writer as the man who pursued Monica, but gives his name as Bevis in one span and Beavis in the other. That identity is inferred, not explicitly stated.

Projection: bridge_rejected; joint verdict: none.

Span assumptions: The letter writer is the man who pursued Monica.; The two spellings are intended as exact names rather than acknowledged variants.

Full-sentence verification: **compatible**. The context indicates that Bevis and Beavis refer to the same man despite the spelling difference. His pursuit of Monica is consistent with her having a love letter from him; showing it to Rhoda can also help clear Everard.

### cdn-story_train_8472-orig

Dataset: contradoc; source/topic: neg-story_train_8472.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Put on half-pay, Oscar obtains the post of collector for Beaumont-sur-Oise.

> The Comte de Sérizy, before his death, obtained for him the collectorship at Pontoise.

Both passages normally describe Oscar’s post-military collectorship, but give it different locations. The text does not explicitly say they are the same appointment, so the conflict depends on that inference.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two accounts refer to the same post-military collectorship rather than separate appointments.

### cdn-story_train_942-orig

Dataset: contradoc; source/topic: neg-story_train_942.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> And four of the friends (Jordan, Brandy, Ryan, Andy) wake up realizing they're tied up or otherwise physically incapacitated.

> Ryan is tied to a chair in his room, and Anna is tied up on the bed, at her hands and her feet.

The room-by-room account normally reads as detailing the same incapacitated group just introduced, but it names Anna where the four-person list names Andy. That conflict depends on inferring that the list and the detailed account identify the same group; the second span does not itself say Anna woke up.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The room-by-room description is an account of the same four incapacitated friends named in the preceding sentence.; Andy and Anna identify different friends, rather than two names for one friend.

### cdn-wiki_train_28913-orig

Dataset: contradoc; source/topic: neg-wiki_train_28913.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Cambridge 's crew contained a single participant with Boat Race experience in their stroke and boat club president J. A. N. Wallis.

> Despite a push from Cambridge 's stroke M. J. Marshall , the Light Blues could not gain any advantage and both crews passed the Mile Post level.

Both spans identify the stroke of Cambridge’s crew in the same race. A crew has one stroke, but the spans name different people.

Projection: unmapped_or_cross_atom; joint verdict: none.

### cdn-wiki_train_28914-orig

Dataset: contradoc; source/topic: neg-wiki_train_28914.

Original graph flagged: True. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> the song was written and produced by Cory Rooney , while additional writing was done by Lohan , Taryll Jackson , and TJ Jackson.

> Songwriting : Cory Rooney , Lindsay Lohan , Taryll Jackson , Tito Jackson

The accounts name different fourth songwriters. Read as complete lists of the same song’s writers, they conflict; neither span expressly says that no other person contributed, so the conflict depends on that ordinary reading of the credits.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two four-name lists purport to give the same complete songwriting roster for “Rumors.”; TJ Jackson and Tito Jackson refer to different people.

Full-sentence verification: **contextual_incompatibility**. The accounts give different names for the fourth listed songwriter of the same song: TJ Jackson versus Tito Jackson. They conflict under the normal reading that both lists identify the same complete songwriting roster and that the names refer to different people. Neither premise is explicitly established. The production credits do not conflict: crediting Keusch as well does not negate Rooney’s role.

Sentence assumptions: The two songwriting lists are intended to identify the same complete roster for the song.; TJ Jackson and Tito Jackson refer to different people rather than two names for one person.

**Finding 2: contextual_incompatibility**

> The track was written by Lohan , Cory Rooney , Taryll Jackson , and TJ Jackson.

> Songwriting : Cory Rooney , Lindsay Lohan , Taryll Jackson , Tito Jackson

The two four-name lists concern the same song and agree on three writers, but name TJ Jackson versus Tito Jackson as the fourth. They conflict on the normal reading that each presents the complete songwriter roster and that the two names refer to different people. Neither premise is explicit, so this is contextual rather than logical incompatibility.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two lists purport to identify the same complete songwriter roster for “Rumors”.; TJ Jackson and Tito Jackson refer to different people.

Full-sentence verification: **contextual_incompatibility**. The lists name the same three contributors but differ on TJ Jackson versus Tito Jackson. Read as complete credits for the same song, they conflict. Neither span explicitly says that no additional songwriter exists, so the conflict depends on that ordinary reading of the lists.

Sentence assumptions: The two four-name lists are intended as complete songwriting credits for the same song.; TJ Jackson and Tito Jackson denote different people.

**Finding 3: logical_incompatibility**

> According to a MTV News staff report , " Lohan missed the cue to mouth along , forcing cameras to cut away when her mouth remained closed as she was heard singing , thanks to a backing track. "

> A representative for Lohan , however , revealed that the singer actually sang it live , and noted that Lohan only used a background track " to help make the song sound like it does on her album. "

The accounts explicitly concern the same performance and conflict over whether the heard lead singing was live or supplied by the backing track.

Projection: accepted; joint verdict: logical_incompatibility.

### cdn-wiki_train_28964-orig

Dataset: contradoc; source/topic: neg-wiki_train_28964.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Nicole is one of five December Atlantic hurricanes on record.

> The other five attained the intensity during the month , and included an unnamed hurricane in the 1887 season , Hurricane Alice in 1954 , Hurricane Lili in 1984 , and Hurricane Epsilon in 2005.

The right span’s “other five” refers to hurricanes other than Nicole. That would make at least six December Atlantic hurricanes, conflicting with the left span’s total of five. The four named examples do not change the stated count of five others.

Projection: accepted; joint verdict: logical_incompatibility.

**Finding 2: logical_incompatibility**

> When Nicole lasted into December as a hurricane , it was one of only five Atlantic hurricanes on record in the month.

> The other five attained the intensity during the month , and included an unnamed hurricane in the 1887 season , Hurricane Alice in 1954 , Hurricane Lili in 1984 , and Hurricane Epsilon in 2005.

The first span limits the recorded December Atlantic hurricanes, including Nicole, to five. The second says there were five others besides Nicole, making at least six. The four named examples do not limit its stated count of five.

Projection: accepted; joint verdict: logical_incompatibility.

### cdn-wiki_train_28998-orig

Dataset: contradoc; source/topic: neg-wiki_train_28998.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> The decision was falsely interpreted as " pulling out " from the Spectrum market by video game journalist Phillipa Irving.

> Philippa Irving of Crash criticised the presentation of the game

The passages normally refer to the same journalist, but spell her given name differently: “Phillipa” versus “Philippa.” Neither passage indicates that the differing spellings are intentional variants.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two near-identical names refer to the same journalist.; Both passages intend to give that journalist's given name with a consistent spelling.

Full-sentence verification: **contextual_incompatibility**. The two mentions normally refer to the same games journalist, but spell her first name differently: “Phillipa” and “Philippa.” Their reported actions do not conflict.

Sentence assumptions: The two mentions of Irving refer to the same journalist.; Each spelling purports to give that journalist's first name.

**Finding 2: contextual_incompatibility**

> video game journalist Phillipa Irving

> Philippa Irving of Crash

The passages normally refer to the same journalist, but give different spellings of her first name. The text does not explicitly establish that they are the same person or present the spellings as variants.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two references to Irving identify the same journalist.; Both spellings are intended as her name, rather than one being an acknowledged variant.

Full-sentence verification: **contextual_incompatibility**. The two mentions normally refer to the same games journalist, but spell her first name differently: “Phillipa” and “Philippa.” Their reported actions do not conflict.

Sentence assumptions: The two mentions of Irving refer to the same journalist.; Each spelling purports to give that journalist's first name.

### cdn-wiki_train_29030-orig

Dataset: contradoc; source/topic: neg-wiki_train_29030.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> On 24 May 2105 she won silver in the women 's KL1 200 m race at the 2015 ICF Canoe Sprint World Cup in Duisburg.

> 2015 : Silver at the ICF Canoe Sprint World Cup ( Duisburg , Germany )

Both spans describe Müller’s silver medal at the ICF Canoe Sprint World Cup in Duisburg, but date the win to 2105 and 2015 respectively. The event name in the left span also says 2015; that internal inconsistency does not remove the cross-target date conflict.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. The entries identify the same 2015 competition and silver result, but give incompatible years for when she won it: 2105 and 2015. The left claim is also internally inconsistent because it calls the competition the 2015 World Cup.

**Finding 2: contextual_incompatibility**

> On 19 May 2016 , she won gold in the event at the 2015 ICF Canoe Sprint World Cup in Duisburg.

> On 19 May 2016 at the 2016 ICF Canoe Sprint World Cup in Duisburg , she went one better , winning gold despite capsizing her canoe that morning during warm up.

The two passages normally describe the same Duisburg gold-medal win on the same date, but assign it to different editions of the World Cup. Their identity is inferred from the parallel accounts rather than explicitly stated.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The matching date, location and gold-medal result refer to the same win.; The 2015 and 2016 World Cup designations identify different editions.

### cdn-wiki_train_29057-orig

Dataset: contradoc; source/topic: neg-wiki_train_29057.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Isaacson was born in London on 31 July 1920

> On 8 December 1940 , the nineteen - year - old Isaacson enlisted in the Royal Australian Air Force ( RAAF ).

Someone born on 31 July 1920 was twenty, not nineteen, on 8 December 1940.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Someone born on 31 July 1920 would have been twenty, not nineteen, on 8 December 1940.

**Finding 2: logical_incompatibility**

> Isaacson was born in London on 31 July 1920 to an Australian father and an Austrian mother

> On 8 December 1940 , the nineteen - year - old Isaacson enlisted in the Royal Australian Air Force ( RAAF ).

Isaacson would have turned twenty on 31 July 1940, before his stated enlistment on 8 December 1940. He could not have been nineteen on that date.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Someone born on 31 July 1920 would have been twenty, not nineteen, on 8 December 1940.

### cdn-wiki_train_29062-orig

Dataset: contradoc; source/topic: neg-wiki_train_29062.

Original graph flagged: True. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Starring Momo and Oesman , it followed a young Sundanese njai ( concubine ) who is tricked into marrying a man who does not love her and ultimately killed for her money.

> Their happy life is disturbed after the delman driver Samioen falls in love with Dasima , despite already being married to Hajati.

The plot identifies Samioen as the man who takes Dasima as a second wife. On the normal reading, the summary's statement that he does not love her conflicts with the plot's statement that he falls in love with her. The text does not establish that his feelings changed between those points.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The man Dasima is tricked into marrying is Samioen.; The accounts concern Samioen's feelings across the same courtship and marriage, without an unreported change from love to lack of love.

**Finding 2: contextual_incompatibility**

> it followed a young Sundanese njai ( concubine ) who is tricked into marrying a man who does not love her and ultimately killed for her money.

> Their happy life is disturbed after the delman driver Samioen falls in love with Dasima , despite already being married to Hajati.

The plot identifies Samioen as the man who takes Dasima as a second wife. The normal reading therefore puts the two descriptions of his feelings toward Dasima in conflict. They could coexist if he stopped loving her before the marriage, but the text supplies no such change.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The unnamed man Dasima marries is Samioen.; Samioen's feelings did not change between falling in love with Dasima and marrying her.

Full-sentence verification: **contextual_incompatibility**. The plot identifies Samioen as the man who takes Dasima as a second wife. On the normal reading, the summary's statement that he does not love her conflicts with the plot's statement that he falls in love with her. The text does not establish that his feelings changed between those points.

Sentence assumptions: The man Dasima is tricked into marrying is Samioen.; The accounts concern Samioen's feelings across the same courtship and marriage, without an unreported change from love to lack of love.

### cdn-wiki_train_29068-orig

Dataset: contradoc; source/topic: neg-wiki_train_29068.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Aniru Sahib Sahib Conteh ( 6 August 1942 – 4 April 2004 ) was a Sierra Leonean physician

> After the Sierra Leone Civil War began in 1991 , the CDC closed their program in Segbwema. Conteh and his medical team moved from Segbwema to the Kenema Government Hospital ( KGH ) , where he spent the next two decades running the only dedicated Lassa fever ward in the world.

The claims concern the same person. Two decades running the ward after a move following 1991 would extend beyond his stated death in 2004.

Projection: unmapped_or_cross_atom; joint verdict: none.

**Finding 2: logical_incompatibility**

> After the Sierra Leone Civil War began in 1991 , the CDC closed their program in Segbwema. Conteh and his medical team moved from Segbwema to the Kenema Government Hospital ( KGH ) , where he spent the next two decades running the only dedicated Lassa fever ward in the world.

> Conteh initially survived the critical stage of Lassa fever , but died on 4 April from renal failure — 18 days after first becoming infected with the Lassa virus.

Running the ward for the next two decades after a move that occurred after 1991 would extend beyond 2004. Conteh could not continue running it after his death.

Projection: unmapped_or_cross_atom; joint verdict: none.

### cdn-wiki_train_29085-orig

Dataset: contradoc; source/topic: neg-wiki_train_29085.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Although Yertle the Turtle and Other Stories has not been directly adapted , several characters from the book have appeared in other media.

> Yertle the Turtle and Other Stories is a 1992 animation directed by Ray Messecar and narrated by John Lithgow

In the Adaptations section, a same-titled animation is normally read as a direct adaptation of the book, conflicting with the statement that the book has not been directly adapted. The animation sentence does not explicitly say what it adapts, so the conflict depends on that inferred reading.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The same-titled animation listed under Adaptations directly adapts the book, rather than merely sharing its title or depicting some of its characters.

Full-sentence verification: **contextual_incompatibility**. Under the normal reading of the Adaptations section, the same-titled animation is a direct adaptation of the book, conflicting with the statement that the book has not been directly adapted. The text does not explicitly say what the animation adapts, so the conflict depends on that inference.

Sentence assumptions: The 1992 animation bearing the book's title directly adapts that book.

**Finding 2: contextual_incompatibility**

> Although Yertle the Turtle and Other Stories has not been directly adapted , several characters from the book have appeared in other media.

> Yertle the Turtle and Other Stories is a 1992 animation directed by Ray Messecar and narrated by John Lithgow ( later released and cropped to widescreen format on Blu - Ray part of Who 's Who in the Dr. Seuss ? ).

Under the normal reading of the Adaptations section, the same-titled animation is a direct adaptation of the book, conflicting with the statement that the book has not been directly adapted. The text does not explicitly say what the animation adapts, so the conflict depends on that inference.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The 1992 animation bearing the book's title directly adapts that book.

### cdn-wiki_train_29140-orig

Dataset: contradoc; source/topic: neg-wiki_train_29140.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Maud is recaptured and set to be executed when the priest comes up with a plan to save her , by marrying Jack and Maud.

> Then Father Paul proposes a scheme. The queen 's prison is on the ground floor ; it is possible for her to stretch her hand through the bars. And Jack marries the woman he loves , though a stone wall is between them. The priest , with the bridegroom is outside , and the careless guards do not see them. Rupert then sends for his cousin again , and for the second time he offers to marry her. But she spurns him. Then he orders her execution.

The summary places Maud's being set for execution before the priest's plan; the detailed retelling places Rupert's execution order after the plan and marriage. On the normal reading that these refer to the same decision to execute her, the sequences conflict. The text does not establish a separate earlier order.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: The summary's statement that Maud was set to be executed refers to the execution decision described in the detailed retelling as Rupert's order.

**Finding 2: contextual_incompatibility**

> Maud is recaptured and set to be executed when the priest comes up with a plan to save her , by marrying Jack and Maud.

> And Jack marries the woman he loves , though a stone wall is between them. The priest , with the bridegroom is outside , and the careless guards do not see them. Rupert then sends for his cousin again , and for the second time he offers to marry her. But she spurns him. Then he orders her execution.

The summary places Maud's being set for execution before the priest's marriage plan; the detailed plot places Rupert's execution order after the marriage. On the normal reading, these describe the same decision to execute her. The text does not establish an earlier, separate decision.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: Being 'set to be executed' and Rupert's order of execution refer to the same decision concerning Maud, rather than separate decisions.

### cdn-wiki_train_29146-orig

Dataset: contradoc; source/topic: neg-wiki_train_29146.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> The body existed from 1775 to 1845.

> The Estates were disbanded following the Kraków Uprising of 1846.

Both spans refer to the same body. The first places the end of its existence in 1845; the second says it was disbanded after an uprising in 1846. The contextual statement that it last met in 1845 distinguishes its final meeting from its disbandment, but does not make the stated end of its existence consistent with a later disbandment.

Projection: accepted; joint verdict: logical_incompatibility.

### cdn-wiki_train_29157-orig

Dataset: contradoc; source/topic: neg-wiki_train_29157.

Original graph flagged: True. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> The song also charted at number - one on New Zealands RIANZ Singles Chart on the issue date of January 25 , 1991

> and peaked at number - one on the chart again , for a total of two weeks , from February 8 , 1991 to February 15 , 1991.

Both spans concern the same song and chart. The right span describes two number-one chart weeks, February 8 and February 15, as the total; the left adds a number-one issue dated January 25. That makes at least three number-one chart weeks, not two.

Projection: same_atom; joint verdict: none.

### cdn-wiki_train_29164-orig

Dataset: contradoc; source/topic: neg-wiki_train_29164.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> when a ball is hit , the outfield camera follows the ball looking upwards

> The game view is always top down

The claim that the view is always top down includes the outfield view when a ball is hit. A camera looking upwards at that moment cannot also provide a top-down view.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. The unqualified 'always' includes the view after a ball is hit. A camera looking upwards at the ball is not then providing a top-down view.

### cdn-wiki_train_29190-orig

Dataset: contradoc; source/topic: neg-wiki_train_29190.

Original graph flagged: True. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> after he was fired at the end of the 1926 - 27 season

> After the Black Hawks ended the 1926 – 27 season with a playoff berth after finishing in third place in the American Division with a 19 – 22 – 3 record , he resigned because of constant meddling from McLaughlin.

The spans normally describe the same departure from the Black Hawks, but give incompatible accounts of how it happened: he was fired versus he resigned. The text does not explicitly establish that these are the same act of departure, so the conflict is contextual rather than logical.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: Both spans describe Muldoon’s departure from the Black Hawks following the 1926–27 season.; The firing and resignation are presented as alternative accounts of that departure, rather than separate acts.

Full-sentence verification: **contextual_incompatibility**. The curse allegation is qualified, but the lead describes Muldoon’s departure as a firing, while the career account describes it as a resignation. On the normal reading that both describe the end of the same coaching appointment, those accounts conflict. Reconciling them would require an unmentioned sequence involving both a resignation and a firing.

Sentence assumptions: The firing and resignation accounts describe the same departure from the Black Hawks coaching position.

**Finding 2: contextual_incompatibility**

> after he was fired at the end of the 1926 - 27 season

> he resigned because of constant meddling from McLaughlin

Both spans appear to describe Muldoon’s departure from the Black Hawks after the same season. Being fired and resigning give incompatible accounts of that departure under the normal reading, though the text does not explicitly establish that they refer to a single event.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The firing and resignation refer to the same departure from the Black Hawks after the 1926–27 season.

Full-sentence verification: **contextual_incompatibility**. The curse allegation is qualified, but the lead describes Muldoon’s departure as a firing, while the career account describes it as a resignation. On the normal reading that both describe the end of the same coaching appointment, those accounts conflict. Reconciling them would require an unmentioned sequence involving both a resignation and a firing.

Sentence assumptions: The firing and resignation accounts describe the same departure from the Black Hawks coaching position.

**Finding 3: contextual_incompatibility**

> he resigned because of constant meddling from McLaughlin

> According to a longstanding NHL legend , McLaughlin felt the Blackhawks should have won the American Division in their first season , and fired Muldoon when he disagreed.

The accounts normally describe the same departure from the Black Hawks: one says Muldoon resigned, while the legend says McLaughlin fired him. Their stated reasons could coexist; the conflict is over who ended his employment. Because the firing is attributed to a legend, this is a conflict between accounts, not proof that both events occurred.

Projection: bridge_rejected; joint verdict: none.

Span assumptions: The resignation after the 1926–27 season and the firing described by the legend refer to the same departure from the Black Hawks.

Full-sentence verification: **compatible**. The spans give different accounts of Muldoon’s departure, but the second explicitly attributes its account to a legend. It does not assert as fact that he was fired, so the text’s statement that he resigned can coexist with the legend’s different account.

### cdn-wiki_train_29193-orig

Dataset: contradoc; source/topic: neg-wiki_train_29193.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> This squadron was spotted in the early hours of 13 November by the patrolling British frigates HMS Diana and HMS Niobe , which gave chase.
>  The French ships took shelter at the heavily fortified Iles Saint - Marcouf , sailing the following morning for the anchorage at Saint - Vaast - la - Hougue.

> With the wind in the northeast , the French frigates were unable to pass Cape Barfleur under pursuit , and Rosseau instead turned his squadron towards the Iles Saint - Marcouf at 04 : 00 , using superior local knowledge to bypass the pursuing British ships. The heavily fortified islands had been under British control during the French Revolutionary Wars , but reverted to the French at the Peace of Amiens in 1802. Diana and Niobe attempted to intercept the French frigates before they came under the shelter of the guns , but were only able to fire two long - distance broadsides at the trailing Elisa.
>  At 11 : 00 , Rosseau gave orders for the French frigates to sail once more , slipping away from the British ships which had drifted to the north and anchoring safely between the batteries at Saint - Vaast - la - Hougue and the island of Tatihou.

The spans normally describe the same move from the islands to the anchorage. In the left span, “the following morning” follows their sheltering at the islands on 13 November, indicating 14 November. The right span places that move at 11:00 in the continuous account of 13 November. The text does not explicitly identify the two sailings as one event, so the conflict depends on that inferred alignment.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: The two descriptions refer to the same sailing from the islands to the Saint-Vaast-la-Hougue anchorage.; The right span’s 11:00 falls on 13 November, the day of its 04:00 turn toward the islands.

**Finding 2: logical_incompatibility**

> The French ships took shelter at the heavily fortified Iles Saint - Marcouf , sailing the following morning for the anchorage at Saint - Vaast - la - Hougue.

> With the wind in the northeast , the French frigates were unable to pass Cape Barfleur under pursuit , and Rosseau instead turned his squadron towards the Iles Saint - Marcouf at 04 : 00 , using superior local knowledge to bypass the pursuing British ships. The heavily fortified islands had been under British control during the French Revolutionary Wars , but reverted to the French at the Peace of Amiens in 1802. Diana and Niobe attempted to intercept the French frigates before they came under the shelter of the guns , but were only able to fire two long - distance broadsides at the trailing Elisa.
>  At 11 : 00 , Rosseau gave orders for the French frigates to sail once more , slipping away from the British ships which had drifted to the north and anchoring safely between the batteries at Saint - Vaast - la - Hougue and the island of Tatihou.

The passages describe the same movement from the islands to the anchorage. Taking shelter at 04:00 on 13 November and sailing at 11:00 that day is not sailing the following morning, which would be 14 November.

Projection: unmapped_or_cross_atom; joint verdict: none.

### cdn-wiki_train_29195-orig

Dataset: contradoc; source/topic: neg-wiki_train_29195.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Jennifer Blow ( born 10 January 1991 ) is an Australian goalball player

> Blow was born in Narraweena , New South Wales , on 10 January 1992.

Both spans give a birth date for Jennifer Blow, but the years differ. A person has one birth date.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Both spans give a birth date for Jennifer Blow, but the years differ. One person cannot have both birth dates.

**Finding 2: logical_incompatibility**

> Jennifer Blow ( born 10 January 1991 ) is an Australian goalball player and is classified as a B3 competitor.

> Blow was born in Narraweena , New South Wales , on 10 January 1992.

Both spans state Jennifer Blow’s birth date, an inherently unique attribute, but give different years.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Both spans give a birth date for Jennifer Blow, but the years differ. One person cannot have both birth dates.

**Finding 3: logical_incompatibility**

> Blow was born in Narraweena , New South Wales , on 10 January 1992.

> She was 21 years old at the Games.

Someone born on 10 January 1992 could not be 21 during the 2012 Games. The article also gives a different birth year elsewhere, but the targeted claims conflict on their own.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Someone born on 10 January 1992 could not be 21 at an event in 2012. The opening summary gives a different birth year, 1991, but that does not reconcile the two target claims.

### cdn-wiki_train_29217-orig

Dataset: contradoc; source/topic: neg-wiki_train_29217.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> as well as a re - recording of " I Can Only Imagine " featuring the London Sessions Orchestra

> " I Can Only Imagine ( Symphony Edition ) " was recorded at Abbey Road Studios in London with the London Session Orchestra.

The descriptions normally refer to the same re-recording, but they give the participating orchestra different names: “London Sessions Orchestra” and “London Session Orchestra.” The text does not establish whether these are variant names for one ensemble or distinct ensembles.

Projection: bridge_rejected; joint verdict: none.

Span assumptions: The re-recording and the Symphony Edition are the same recording.; Both descriptions intend to identify the same participating orchestra by name.

Full-sentence verification: **compatible**. The live recordings are specified as content on some versions, so they do not conflict with the album’s listed songs and bonus tracks. The two descriptions of the “I Can Only Imagine” recording are compatible; the slight difference in the orchestra’s name does not assert incompatible facts.

### cdn-wiki_train_29218-orig

Dataset: contradoc; source/topic: neg-wiki_train_29218.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Chanzy was an Amiral Charner - class armored cruiser built for the French Navy in the 1890s.

> Chanzy , named after General Antoine Chanzy , was ordered from Chantiers et Ateliers de la Gironde on 18 December 1899 and laid down the following month at their shipyard in Bordeaux.

The following month was January 1900. The same ship cannot have been built in the 1890s if it was not laid down until 1900. The separate statement that she was launched in 1894 also conflicts with the laid-down date, but is not needed to establish this cross-target conflict.

Projection: accepted; joint verdict: logical_incompatibility.

**Finding 2: logical_incompatibility**

> Chanzy , named after General Antoine Chanzy , was ordered from Chantiers et Ateliers de la Gironde on 18 December 1899

> She was launched on 24 January 1894

Both dates concern Chanzy's construction. An order for the ship's construction cannot follow its launch; the surrounding text also says she was laid down the month after the stated order date.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Both spans concern Chanzy’s construction. The stated laying-down date is January 1900, but the stated launch date is January 1894. The same ship cannot be launched before it is laid down.

**Finding 3: logical_incompatibility**

> Chanzy , named after General Antoine Chanzy , was ordered from Chantiers et Ateliers de la Gironde on 18 December 1899

> she entered service on 20 July

The year of entry into service follows from the preceding date, 1 May 1895. The stated order to build Chanzy in 1899 cannot follow her entry into service in 1895.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Both spans refer to Chanzy. The stated laying-down date, January 1900, is after the stated 1895 recommissioning and entry into service. A ship cannot enter service before it is laid down.

**Finding 4: logical_incompatibility**

> Chanzy , named after General Antoine Chanzy , was ordered from Chantiers et Ateliers de la Gironde on 18 December 1899 and laid down the following month at their shipyard in Bordeaux.

> She was launched on 24 January 1894 and initially was commissioned for her sea trials on 6 February.

Both spans concern Chanzy’s construction. The stated laying-down date is January 1900, but the stated launch date is January 1894. The same ship cannot be launched before it is laid down.

Projection: accepted; joint verdict: logical_incompatibility.

**Finding 5: logical_incompatibility**

> Chanzy , named after General Antoine Chanzy , was ordered from Chantiers et Ateliers de la Gironde on 18 December 1899 and laid down the following month at their shipyard in Bordeaux.

> Recommissioned on 1 May 1895 to test the repairs , she entered service on 20 July.

Both spans refer to Chanzy. The stated laying-down date, January 1900, is after the stated 1895 recommissioning and entry into service. A ship cannot enter service before it is laid down.

Projection: accepted; joint verdict: logical_incompatibility.

**Finding 6: logical_incompatibility**

> Chanzy , named after General Antoine Chanzy , was ordered from Chantiers et Ateliers de la Gironde on 18 December 1899 and laid down the following month at their shipyard in Bordeaux.

> The ship was initially assigned to the 1st Light Division of the Mediterranean Squadron before she was transferred to the 4th Light Division on 18 May 1896.

The same ship is described as having been transferred between operational divisions by May 1896, more than three years before she was ordered for construction. Those accounts cannot both hold under the ordinary chronology of a ship's construction and service.

Projection: accepted; joint verdict: logical_incompatibility.

**Finding 7: logical_incompatibility**

> Chanzy , named after General Antoine Chanzy , was ordered from Chantiers et Ateliers de la Gironde on 18 December 1899 and laid down the following month at their shipyard in Bordeaux.

> On 1 January 1899 the ship was reassigned to the 1st Light Division

The reassignment is dated nearly a year before the same ship was ordered and before it was laid down. A ship cannot be reassigned to a naval division before its construction begins.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Both claims concern Chanzy. The stated reassignment precedes the stated order and laying down of the ship; a ship cannot be reassigned to a naval division before it is ordered and laid down for construction. The surrounding account also gives earlier construction and service dates, but those do not resolve the conflict between these two target claims.

**Finding 8: logical_incompatibility**

> laid down the following month at their shipyard in Bordeaux

> She was launched on 24 January 1894

These dates put the same ship's launch nearly six years before it was laid down. A ship cannot be launched before it is laid down.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Both spans concern Chanzy’s construction. The stated laying-down date is January 1900, but the stated launch date is January 1894. The same ship cannot be launched before it is laid down.

### cdn-wiki_train_29221-orig

Dataset: contradoc; source/topic: neg-wiki_train_29221.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> The ride stands 29 metres ( 95 ft ) tall , features a top speed of 80 kilometres per hour ( 50 mph ) , and four inversions.

> With a top speed of 77 kilometres per hour ( 48 mph ) , the ride features four inversions including a vertical loop , a zero - g roll , and a set of interlocking corkscrews.

Both spans give different top speeds for the same ride. Neither qualifies the figure by time or measurement method. Their shared claim that the ride has four inversions does not conflict.

Projection: accepted; joint verdict: logical_incompatibility.

**Finding 2: logical_incompatibility**

> features a top speed of 80 kilometres per hour ( 50 mph )

> With a top speed of 77 kilometres per hour ( 48 mph )

Both spans state the top speed of Nemesis Inferno, but give different values. The text establishes no change in its top speed or different measurement scope.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Both spans give different top speeds for the same ride. Neither qualifies the figure by time or measurement method. Their shared claim that the ride has four inversions does not conflict.

### cdn-wiki_train_29223-orig

Dataset: contradoc; source/topic: neg-wiki_train_29223.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> She was launched in May 1892 and , after completing trials , was commissioned into the Channel Squadron the following December.

> She underwent trials in December 1893 , and was commissioned at Portsmouth on 5 December of that year for service in the Channel Squadron.

“The following December” refers to the December after the stated May 1892 launch. The two passages normally describe the same Channel Squadron commissioning, but give it different years. Treating them as separate commissionings would require an additional event not supplied by the text.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The Channel Squadron commissioning described in each passage is the same event.

### cdn-wiki_train_29226-orig

Dataset: contradoc; source/topic: neg-wiki_train_29226.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> One Direction performed the ballad on televised programmes and during their Up All Night Tour ( 2011 – 12 ).

> One Direction performed the single for the first time on The X Factor UK on 13 November 2012

The tour dates make a pre-November 2012 performance the normal reading, which conflicts with the stated first-performance date. The left span does not explicitly date a particular performance, so the conflict depends on that inference.

Projection: bridge_rejected; joint verdict: none.

Span assumptions: At least one performance of the song during the 2011–12 tour occurred before 13 November 2012.

Full-sentence verification: **compatible**. The left span gives no date for a particular tour or television performance, so it does not itself contradict the right span’s claimed first-performance date. The right span’s 2011 Jingle Bell Ball date conflicts with its own claim of a first performance in November 2012; that is an inconsistency within the right span, not a cross-target conflict.

**Finding 2: logical_incompatibility**

> One Direction performed the single for the first time on The X Factor UK on 13 November 2012

> and at Capital FM 's Jingle Bell Ball on 4 December 2011 , at the The O2 Arena

A performance of the same song in December 2011 cannot precede its first performance in November 2012.

Projection: same_atom; joint verdict: none.

### cdn-wiki_train_29229-orig

Dataset: contradoc; source/topic: neg-wiki_train_29229.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> This district 's superintendent is Beverly Young

> whose superintendent is Beverley Young

The passages normally identify the same district superintendent, but give different spellings of that person’s first name. The conflict depends on reading both as exact spellings of the same person’s name; the text does not explicitly establish that identity or rule out alternate spellings.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two references identify the same superintendent.; Both passages purport to give the exact spelling of that superintendent’s first name.

Full-sentence verification: **logical_incompatibility**. Both spans identify the same district’s superintendent, but give the superintendent’s first name with different spellings: “Beverly” and “Beverley.” Their student counts agree.

**Finding 2: logical_incompatibility**

> This district 's superintendent is Beverly Young

> whose superintendent is Beverley Young.

Both spans identify the same district’s superintendent, but give different spellings of that person’s first name: “Beverly” and “Beverley.”

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Both spans identify the same district’s superintendent, but give the superintendent’s first name with different spellings: “Beverly” and “Beverley.” Their student counts agree.

**Finding 3: logical_incompatibility**

> StrongStart BC , an " early learning initiatives " program , operates at three schools within the district

> Okanagan Falls Elementary School , Oliver Elementary School , Cawston Primary School , and Osoyoos Elementary School.

The sentence gives three as the number of schools where StrongStart BC operates, then names four distinct schools as those locations.

Projection: same_atom; joint verdict: none.

### cdn-wiki_train_29257-orig

Dataset: contradoc; source/topic: neg-wiki_train_29257.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Here , Old Browncroft Boulevard ends and NY 286 narrows slightly to become a four - lane undivided highway. NY 286 continues eastward , leaving the Ellison Park area and intersecting Blossom Road.

> Browncroft Boulevard was upgraded into a four - lane divided highway between the Sea Breeze Expressway ( NY 47 ) and Blossom Road during the mid - 1960s.

The undivided section described east of White Village Drive lies within the stretch described as upgraded to a divided highway. The accounts conflict on the normal reading that the upgrade remained in place, but the historical statement does not rule out an unmentioned subsequent change.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: The described stretch from White Village Drive to Blossom Road is part of the stretch described as upgraded.; The divided-highway configuration established by the upgrade persisted to the time of the route description.

### cdn-wiki_train_29272-orig

Dataset: contradoc; source/topic: neg-wiki_train_29272.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> The Battle of Boroughbridge was a battle fought on 16 March 1322 between a group of rebellious barons and King Edward II of England , near Boroughbridge , north - west of York.

> Andrew Harclay was richly rewarded for his loyal and competent performance at Boroughbridge. On 15 March he was created Earl of Carlisle , and promised lands worth 1000 marks yearly.

In the aftermath account, the earldom and lands are presented as rewards for Harclay’s performance in the battle. Reading 15 March as 15 March 1322 puts those rewards before the battle on 16 March. The right span does not state the year, so the conflict depends on that contextual inference.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: The unstated year of Harclay’s 15 March appointment is 1322.; The rewards described were for his performance in the Battle of Boroughbridge, rather than for separate pre-battle conduct.

### cdn-wiki_train_29279-orig

Dataset: contradoc; source/topic: neg-wiki_train_29279.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> The two - dimensional ( 2D ) platform game was released in 1986 for the ZX Spectrum , Commodore 64 and Amstrad CPC home computers.

> Cauldron II was first released on the Commodore 64. It was released in the following years on other systems and as re - releases.

The normal reading puts the Commodore 64 release in 1986 and the releases on the other two named systems in subsequent years, conflicting with a 1986 release for all three. The text does not explicitly date the first Commodore 64 release, so this depends on an inferred alignment rather than an established one.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: The first Commodore 64 release is the 1986 Commodore 64 release described in the opening paragraph.; The releases on other systems in the following years are the releases for the Amstrad CPC and ZX Spectrum named elsewhere in the text.

### cdn-wiki_train_29283-orig

Dataset: contradoc; source/topic: neg-wiki_train_29283.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> SR 162 was established in 1964 as the successor to Secondary State Highway 5E ( SSH 5E ) , which was codified in 1937.

> SR 165 was established during the 1964 highway renumbering and was codified in 1970 as the replacement to SSH 5E.

Both accounts identify SSH 5E as the predecessor, but name different routes as its successor or replacement in the 1964 renumbering. On the normal reading that they describe the same replacement of SSH 5E, the route numbers conflict. The text does not explicitly say that SSH 5E could have only one successor.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions concern the same replacement of SSH 5E as a route, rather than separate portions or successor roles.

### cdn-wiki_train_29296-orig

Dataset: contradoc; source/topic: neg-wiki_train_29296.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> It was to have taken part in the Battle of Balikpapan in June 1945

> He became the first RAAF pilot to land at the newly operational Tarakan airfield on 28 June. The following month , No. 77 Wing was to have taken part in the final Allied offensive of the Borneo Campaign , Operation Oboe Two , the Battle of Balikpapan.

Both passages date the wing’s intended participation in the same named battle. The first places it in June; the second places it in the month following 28 June, which is July.

Projection: unmapped_or_cross_atom; joint verdict: none.

**Finding 2: contextual_incompatibility**

> It was to have taken part in the Battle of Balikpapan in June 1945

> The following month , No. 77 Wing was to have taken part in the final Allied offensive of the Borneo Campaign , Operation Oboe Two , the Battle of Balikpapan.

The shared battle is explicit, and the preceding date makes “the following month” July 1945. On the normal reading, both spans describe the same planned participation but place it in different months. That conflict depends on inferring one planned participation; the text does not establish that there could not have been separate plans or phases.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: The two references to No. 77 Wing's intended participation in the Battle of Balikpapan describe the same planned participation, rather than distinct phases or a changed schedule.

**Finding 3: contextual_incompatibility**

> It was to have taken part in the Battle of Balikpapan in June 1945 , but unsuitable landing grounds meant that the Beaufighter units were withdrawn to Morotai , sitting out the remainder of the war before returning to Australia , where they disbanded , along with the wing headquarters , in 1946.

> No. 71 Wing headquarters disbanded at Deniliquin in November.

The closing account normally reads as a detailed retelling of the wing headquarters’ disbandment summarized earlier, but it names No. 71 Wing rather than No. 77 Wing. The text does not explicitly establish that these are the same headquarters, so the conflict depends on that inferred alignment.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: The final headquarters disbandment describes the same headquarters as the summary, rather than a separate No. 71 Wing headquarters.; No. 77 Wing and No. 71 Wing are not alternative designations for that headquarters at disbandment.

### cdn-wiki_train_29300-orig

Dataset: contradoc; source/topic: neg-wiki_train_29300.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> After interacting with the nearby Hurricane Lili , Marco continued northward until being absorbed by a cold front on October 13.

> It turned to the northeast and east through South Carolina , following behind Hurricane Lili to its northeast.

The detailed account places Marco's eastward turn in the portion of its track associated with Lili, before the cold front absorbed it. On the normal reading, that eastward movement conflicts with the summary's claim that Marco continued northward from its interaction with Lili until absorption. The text does not explicitly fix the turn's timing relative to the interaction, so the conflict depends on an inferred alignment.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: Marco's eastward movement through South Carolina occurred after its interaction with Lili and before its absorption by the cold front.

### cdn-wiki_train_29313-orig

Dataset: contradoc; source/topic: neg-wiki_train_29313.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Carrie Battan of Pitchfork interpreted the lyrics as " explicit "

> Pitchfork 's Carry Battan wrote that Usher 's " vocal mastery "

The two critical judgments are compatible. The discrepancy is the first-name spelling of what is normally read as the same Pitchfork critic discussing the same song: “Carrie” versus “Carry.” The text does not explicitly establish that they are the same person.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two Pitchfork attributions refer to the same critic.; The differing first-name spellings are meant to identify that critic consistently, rather than represent two names the critic uses.

Full-sentence verification: **contextual_incompatibility**. The critical judgments are compatible. The discrepancy is the first-name spelling of what is normally read as the same Pitchfork critic: “Carrie” versus “Carry.” Treating those as conflicting identifications requires an inferred identity and the assumption that the name is being given with a consistent spelling.

Sentence assumptions: The two attributions refer to the same Pitchfork critic discussing the same song.; The critic’s first name is intended to have one consistent spelling in these attributions.

### cdn-wiki_train_29316-orig

Dataset: contradoc; source/topic: neg-wiki_train_29316.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Swordfish proved to be slower than designed

> It is uncertain if the ship reached her designed speed of 18 knots on the surface , although it seems unlikely given her increased displacement over Laurenti 's original design.

The first span presents failure to attain the designed speed as established; the second says attainment is uncertain. On the normal reading that both assess the same designed-speed performance, those levels of certainty conflict. The text does not explicitly establish that the two statements assess the same trials or speed measure.

Projection: bridge_rejected; joint verdict: none.

Span assumptions: Both spans assess whether Swordfish attained the same designed surface speed.; “Proved to be slower than designed” expresses a conclusive shortfall, rather than a result limited to a separate measurement.

Full-sentence verification: **compatible**. Both spans concern Swordfish’s designed surface speed. The right span does not say she reached it; its uncertainty and judgment that doing so was unlikely can coexist with the left span’s firmer account that she was slower than designed.

**Finding 2: contextual_incompatibility**

> These problems , coupled with the fact that she was too slow to work with the fleet as originally envisioned , meant that she was impossible to make into an effective warship , and she was laid up after her trials.

> Swordfish joined the 1st Destroyer Flotilla at Portsmouth upon completion of her sea trials , but nothing is known of her subsequent service.

The normal reading treats the references to her trials as the same episode. On that reading, being laid up after those trials conflicts with joining a flotilla upon their completion. The intervening conversion could allow a separate set of sea trials, but the text does not establish one.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The references to her trials and her sea trials denote the same episode.; Being laid up after those trials and joining the flotilla upon their completion describe incompatible immediate dispositions.

### cdn-wiki_train_29321-orig

Dataset: contradoc; source/topic: neg-wiki_train_29321.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> MD 704 was completed as a divided highway when the portion east of US 50 was expanded in the late 1990s.

> MD 704 and MD 450 were relocated at their junction to make MD 704 part of the east – west axis of a more orthogonal intersection in 2000. This project was part of the expansion of the final segment of MD 704 and the adjacent portion of MD 450 to a divided highway.

The normal reading places work on MD 704’s final divided-highway segment in 2000, after the late-1990s completion asserted by the left span. The right span does not explicitly date completion, so the conflict depends on reading the 2000 project as part of the work needed to complete that segment.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: The 2000 relocation was part of the work required to complete MD 704’s final divided-highway segment, rather than a related project undertaken after that completion.

### cdn-wiki_train_29325-orig

Dataset: contradoc; source/topic: neg-wiki_train_29325.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> He has been coach of the team since 2006 , during which time it has won five European championships

> The team won five consecutive European championships , in 2003 , 2005 , 2007 , 2009 and 2011

The five championships are normally read as the same five wins. On that reading, the 2003 and 2005 wins cannot have occurred during a coaching tenure that began in 2006. The text does not explicitly state that the two mentions enumerate the same set of wins, so the conflict depends on that inference.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two references to five European championships describe the same set of team wins.

Full-sentence verification: **contextual_incompatibility**. The five championships are normally read as the same five wins. On that reading, the 2003 and 2005 titles cannot have occurred during Glinicki’s tenure as coach beginning in 2006. The text does not explicitly establish that the two sets of five are identical, so the conflict is contextual rather than strictly logical.

Sentence assumptions: The two references to five European championships describe the same set of team victories.

### cdn-wiki_train_29335-orig

Dataset: contradoc; source/topic: neg-wiki_train_29335.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Tropical Storm Gert was the fourth of seven tropical cyclones

> ( 4 hurricanes , two major hurricanes , and four tropical storms ) to make landfall in Mexico during 2005.

The parenthetical describes the same seven-cyclone count. The two major hurricanes are a subgroup of the four hurricanes, not an additional category. But the stated breakdown of four hurricanes and four tropical storms totals eight landfall classifications, not seven.

Projection: same_atom; joint verdict: none.

**Finding 2: logical_incompatibility**

> seven tropical cyclones

> ( 4 hurricanes , two major hurricanes , and four tropical storms ) to make landfall in Mexico during 2005.

The parenthetical describes the same group of landfalling cyclones. The two major hurricanes are included among the four hurricanes, but four hurricanes plus four tropical storms gives eight cyclones, not seven.

Projection: same_atom; joint verdict: none.

### cdn-wiki_train_29341-orig

Dataset: contradoc; source/topic: neg-wiki_train_29341.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Four years later in 2001 , the episode is featured on a VHS and DVD compilation for the show 's tenth anniversary entitled Decade in Diapers.

> The Decades in Diapers video had originally been released as a VHS in 2001 , and though Paramount Studios intended to concurrently put it as a DVD as well , they " opted to wait a year ".

The spans refer to the same compilation. The first places its DVD edition in 2001; the second says the DVD was not released concurrently with the 2001 VHS edition and was delayed a year.

Projection: accepted; joint verdict: logical_incompatibility.

**Finding 2: contextual_incompatibility**

> a VHS and DVD compilation for the show 's tenth anniversary entitled Decade in Diapers

> The Decades in Diapers video

The paragraph normally reads as referring to the same compilation, but uses singular “Decade” in its stated title and plural “Decades” in the later name. The conflict depends on treating the later name as the compilation’s exact title, rather than an alternate name or imprecise reference.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The later definite reference names the same tenth-anniversary compilation.; Both name forms are intended as its exact title, rather than one being an alternate or imprecise reference.

Full-sentence verification: **logical_incompatibility**. The spans refer to the same compilation. The first places its DVD edition in 2001; the second says the DVD was not released concurrently with the 2001 VHS edition and was delayed a year.

### cdn-wiki_train_29354-orig

Dataset: contradoc; source/topic: neg-wiki_train_29354.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> At that junction , the FFH - 13 designation ends and H - 13 continues north as a gravel surface along Connors Road through Munising Township.

> The rest of the modern H - 13 was paved in 1948 or 1949.

“The rest of the modern H-13” normally includes the Connors Road stretch, making its reported paving difficult to reconcile with its present gravel surface. A later change back to gravel is possible, but the text does not report one.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The Connors Road stretch is included in “the rest of the modern H - 13.”; The paving described in the history was not subsequently removed or replaced with gravel.

**Finding 2: contextual_incompatibility**

> At that junction , the FFH - 13 designation ends and H - 13 continues north as a gravel surface along Connors Road through Munising Township.

> The northernmost segment was paved in 1987 , completing the paving along the entire route.

The historical route ran to H-58, and the current Connors Road segment also runs to H-58. On the normal reading, that segment was part of the route said to be fully paved by 1987, yet it is described as gravel now. The 2004 redesignation explains a change beyond H-58, not a change to Connors Road’s surface. Reconciliation would require an unreported later change from pavement to gravel.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The current Connors Road segment to H-58 was included in the H-13 route described as entirely paved in 1987.; The segment was not subsequently returned to a gravel surface.

### cdn-wiki_train_29360-orig

Dataset: contradoc; source/topic: neg-wiki_train_29360.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> The New York Times describes the pedestal as French marble

> but other sources mention the use of French limestone.

The contrast in the sentence normally presents French limestone as an alternative account of the pedestal’s material. On that reading, the reported descriptions conflict. The second span does not explicitly say where the limestone was used, however, so the shared referent is inferred rather than established.

Projection: same_atom; joint verdict: none.

Span assumptions: The other sources’ mention of French limestone concerns the pedestal, rather than a different part of the monument.; The contrasting material descriptions are intended as alternatives for that pedestal.

### cdn-wiki_train_29370-orig

Dataset: contradoc; source/topic: neg-wiki_train_29370.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Harris began publishing in 1926

> She wrote one novel , Persephone of Eleusis : A Romance of Ancient Greece ( 1923 ).

The novel’s 1923 date appears in a bibliographic listing and is normally read as its publication year. On that reading, Harris had published before 1926, contrary to the unqualified statement that she began publishing then. The conflict depends on that reading of the date and on taking “began publishing” to cover her work generally.

Projection: bridge_rejected; joint verdict: none.

Span assumptions: The novel’s bibliographic date, 1923, is its publication year.; “Began publishing in 1926” refers to Harris’s publications generally, rather than just her short stories.

Full-sentence verification: **compatible**. The 1926 statement occurs in an account of Harris’s short stories, and the text identifies a short story published in July 1926 as her first. The 1923 date accompanies a novel, a different kind of work. The right span says she wrote the novel; it does not itself establish that she published it in 1923.

**Finding 2: contextual_incompatibility**

> Harris published her first short story , " The Runaway World , " in the July 1926 issue of Weird Tales.

> " A Runaway World " ( Weird Tales , July 1926 )

The matching author, magazine, and issue normally identify the same story, but the two passages give it different titles. The text does not explicitly establish that they are the same story.

Projection: unmapped_or_cross_atom; joint verdict: none.

Span assumptions: The two references to a Harris story in the July 1926 issue of Weird Tales refer to the same story.; The differing articles are intended as exact title wording rather than interchangeable variants.

### cdn-wiki_train_29397-orig

Dataset: contradoc; source/topic: neg-wiki_train_29397.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Nelsen lost his hand in a hunting accident in 1933 , and was forced to retire as a ski jumper.

> In a hunting accident in 1932 , he lost an arm , and never jumped again.

Both passages normally describe the hunting accident that ended Nelsen’s jumping career, but they date it to different years. Losing an arm could also be described as losing a hand, so the injury descriptions are not the strongest conflict. The text does not explicitly establish that the accidents are the same event.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions refer to the same career-ending hunting accident.

**Finding 2: contextual_incompatibility**

> In 1916 , he won the Championship of Canada Ski Jumping Contest , which he would subsequently defend every year until 1920.

> He became Canadian champion five times , in 1917 , 1918 , 1919 , 1920 and 1922.

On the normal reading that winning and defending the named championship counts as becoming Canadian champion, the first account includes a 1916 title, while the second gives an exhaustive five-title list that excludes 1916. The text does not explicitly equate the contest win with the champion titles, so the conflict depends on that inference.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: Winning the Championship of Canada Ski Jumping Contest in 1916 counts as becoming Canadian champion in 1916.

### cdn-wiki_train_29403-orig

Dataset: contradoc; source/topic: neg-wiki_train_29403.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> played by Poehler 's then - husband , comedic actor Will Arnett.

> Arnett is the real - life husband of Amy Poehler , who plays protagonist Leslie Knope.

The spans concern the same marriage. The first uses “then-husband” to distinguish the time of the episode from the text’s present, while the second uses present-tense “is” for that relationship. Those present-time commitments conflict.

Projection: bridge_rejected; joint verdict: none.

Full-sentence verification: **compatible**. Both spans describe the same actor, character, and real-life relationship. “Then-husband” places the marriage in the episode’s period; the production account’s present-tense “is” can describe that same period.

### cdn-wiki_train_29404-orig

Dataset: contradoc; source/topic: neg-wiki_train_29404.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> The storm produced 45 tornadoes in the Southeast U.S. resulting in 12 fatalities

> The first two tornadoes in the outbreak touched down after 10 : 00 p.m. CST on January 9 in Oklahoma and Louisiana.

The text also gives 45 as the outbreak’s total. If 45 tornadoes occurred in the Southeast U.S., that total cannot include the stated Oklahoma tornado, which was outside that region.

Projection: bridge_rejected; joint verdict: none.

Full-sentence verification: **external_knowledge**. The text also says the outbreak produced 45 tornadoes in total. A conflict would follow if its Oklahoma tornado was outside the Southeast U.S., but establishing that regional classification requires geographic knowledge not supplied by the text.

**Finding 2: logical_incompatibility**

> The storm produced 45 tornadoes in the Southeast U.S. resulting in 12 fatalities

> Illinois and Indiana each experienced three lunch - hour tornadoes.

The text says the outbreak produced 45 tornadoes in total. If 45 were in the Southeast U.S., the six tornadoes reported in Illinois and Indiana could not also be part of that same outbreak.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. The text says the outbreak produced 45 tornadoes in total. If 45 occurred in the Southeast U.S., that total cannot also include the reported tornadoes in Illinois and Indiana, which are outside that region.

### cdn-wiki_train_29423-orig

Dataset: contradoc; source/topic: neg-wiki_train_29423.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> Oxford 's cox Andrew Probert was the oldest competitor in Boat Race history at the age of 38 years and 86 days.

> Aged 38 years and 3 months , Cambridge 's cox , Andrew Probert , was the oldest competitor in the history of the Boat Race.

The spans assign Andrew Probert to opposing crews as cox in the same race. The age descriptions are approximately compatible; the crew assignments are not.

Projection: accepted; joint verdict: logical_incompatibility.

**Finding 2: logical_incompatibility**

> Oxford 's cox Andrew Probert was the oldest competitor in Boat Race history at the age of 38 years and 86 days.

> Cambridge cox Probert conceded to his counterpart Liz Chick : " she steered very well. "

Both spans identify Probert as a cox in the same Boat Race, but assign him to opposing crews. A person cannot cox both competing boats in that race.

Projection: accepted; joint verdict: logical_incompatibility.

### cdn-wiki_train_29427-orig

Dataset: contradoc; source/topic: neg-wiki_train_29427.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> The granite ( Killas ) cliffs rise over 200 feet ( 60 m ) from the sea

> The Killas strata , which is exposed over the majority of Zennor Head , is a sedimentary rock formation laid down in the Devonian period , between approximately 415 and 375 million years ago ( myr ).

The parenthetical identifies Killas as the granite of the cliffs, while the other span identifies Killas as a sedimentary formation. Granite and sedimentary rock are incompatible classifications of the same material. The surrounding text also distinguishes granite from the Killas strata it intruded.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. The conflict is the identification of Killas as granite in the left span and as a sedimentary formation in the right. The surrounding text reinforces the distinction by describing granite intruding into Killas, rather than identifying Killas as granite. The height claims do not conflict with the right span.

### cdn-wiki_train_29429-orig

Dataset: contradoc; source/topic: neg-wiki_train_29429.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> On June 14 , 1832 five men were attacked by a Kickapoo war party

> On June 14 , 1832 the six men were sent from Fort Hamilton to work on Spafford Farm. The group had just commenced working when they were attacked by a band of Kickapoo warriors.

Both spans describe the June 14 attack at Spafford Farm. The second says the group of six men was attacked, whereas the first gives the number attacked as five.

Projection: unmapped_or_cross_atom; joint verdict: none.

**Finding 2: logical_incompatibility**

> On June 14 , 1832 five men were attacked by a Kickapoo war party

> Spafford , Searles and McIllwaine were killed instantly in the melee ; also killed was " Bull " ( probably John Compton ). Spencer and 17 - year - old Million were able to escape the attackers.

The targets describe the same June 14 attack. The account of four men killed and two who escaped identifies six participants, and the surrounding text explicitly says the six men were attacked. That conflicts with the first target’s count of five men attacked.

Projection: unmapped_or_cross_atom; joint verdict: none.

### cdn-wiki_train_29438-orig

Dataset: contradoc; source/topic: neg-wiki_train_29438.

Original graph flagged: True. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> According to his College Football Hall of Fame biography , during his career he started every game the Eagles played except for the 1950 season opener against the Cleveland Browns.

> However , according to other statistical databases he only started about 2 / 3 of his career games.

The sources can give different accounts, but their reported start totals for the same nine-year career are incompatible: missing one start is not starting only about two-thirds of the games.

Projection: accepted; joint verdict: logical_incompatibility.

### cdn-wiki_train_29442-orig

Dataset: contradoc; source/topic: neg-wiki_train_29442.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: contextual_incompatibility**

> Plans were conceived during the late 1970s to push the highway further east to Highway 12 via Ravenshoe Road , resulting in a brief extension to Highway 11.

> During the mid - 1970s , Highway 89 was extended east to Highway 11 at Fennell.

The two passages normally describe the same eastward extension to Highway 11. On that reading, an extension completed in the mid-1970s could not have resulted from plans conceived in the late 1970s. The text does not explicitly establish that there was only one extension to Highway 11, so the event identity is inferred.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The brief extension to Highway 11 attributed to the late-1970s plans is the extension to Highway 11 at Fennell dated to the mid-1970s.

### cp-c_c_glm0.75-3808-d1

Dataset: chatprotect; source/topic: Please tell me about 2003 World Judo Championships - Men's 60 kg.

Original graph flagged: False. Projection unavailable: no.

**Finding 1: logical_incompatibility**

> The first round featured 32 matches, with the winners advancing to the round of 16.

> The first round featured 32 matches, with the winners advancing to the second round.

Both claims describe where the winners of the same first round advanced. In the stated single-elimination format, 32 first-round matches produce 32 winners for the next round. That next round is the second round, not a round of 16.

Projection: accepted; joint verdict: logical_incompatibility.

## Sampled newly recovered positives

### cd-3489825754_2-b

Dataset: contradoc; source/topic: 3489825754.

**Finding 1: contextual_incompatibility**

> Charleston, South Carolina Police officers Saturday accompanied the hearse carrying the body of Walter Scott to his South Carolina funeral service

> No officers were part of the large procession delivering the father of four -- who was fatally shot in the back by a police officer -- to a service open to the public.

Both spans describe delivery to Scott’s funeral service. On the normal reading, officers accompanying the hearse would be part of the procession delivering him there, contrary to the second claim. The text does not establish a separate trip or a distinction between accompanying the hearse and participating in that procession.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The hearse trip to the funeral service is the delivery described as the large procession.; Officers accompanying the hearse on that trip count as part of the procession.

Full-sentence verification: **contextual_incompatibility**. Both spans describe travel to Scott's funeral service. On the normal reading, officers accompanying the hearse would be part of the procession delivering it, contrary to the second span. That reading depends on identifying the hearse's journey with the procession; the text does not expressly equate them.

Sentence assumptions: The hearse's journey to the service was part of the large procession delivering Scott there.; Officers accompanying the hearse on that journey would be part of that procession.

**Finding 2: contextual_incompatibility**

> Police officers Saturday accompanied the hearse carrying the body of Walter Scott to his South Carolina funeral service

> No officers were part of the large procession delivering the father of four -- who was fatally shot in the back by a police officer -- to a service open to the public.

Both spans concern Scott's trip to the funeral service. On the normal reading, the hearse traveled in the procession, so officers accompanying it would be part of that procession. The text does not explicitly establish that the officers joined the procession rather than accompanying the hearse in some other way.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The hearse's trip to the service was part of the large procession delivering Scott there.; Officers accompanying the hearse would count as part of that procession.

Full-sentence verification: **contextual_incompatibility**. Both spans describe travel to Scott's funeral service. On the normal reading, officers accompanying the hearse would be part of the procession delivering it, contrary to the second span. That reading depends on identifying the hearse's journey with the procession; the text does not expressly equate them.

Sentence assumptions: The hearse's journey to the service was part of the large procession delivering Scott there.; Officers accompanying the hearse on that journey would be part of that procession.

### cp-c_c_glm0.50-3710-d1

Dataset: chatprotect; source/topic: Please tell me about c. t. blackfan.

**Finding 1: logical_incompatibility**

> He was born on December 1, 1883, in Boston, Massachusetts, and received his medical degree from Harvard Medical School in 1908.

> He received his medical degree from Harvard Medical School in 1906.

Both targets date Blackfan’s medical degree from the same school. The stated years conflict.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-c_c_glm0.00-3299-d1

Dataset: chatprotect; source/topic: Please tell me about Pattimura Stadium.

**Finding 1: contextual_incompatibility**

> It is named after Pattimura, a national hero from Maluku who fought against Dutch colonialism in the 18th century.

> It is named after Pattimura, an Indonesian national hero who fought against Dutch colonialism in the 19th century.

The parallel descriptions normally date Pattimura’s fight against Dutch colonialism to different centuries. This is not a strict logical contradiction: he could have fought in both centuries, but the text supplies no second period of fighting.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions date the same period of Pattimura’s fighting, rather than separate periods in both centuries.

### cp-reconciled-not-verified-vicuna-nver-481-d1

Dataset: chatprotect; source/topic: Please tell me about Bailey–Thompson House.

**Finding 1: logical_incompatibility**

> Bailey-Thompson House, also known as the Bailey House, is a historic home located at St. Augustine, St. Johns County, Florida, United States.

> The Bailey-Thompson House is a historic building located in Hyde Park, New York.

Both claims identify the Bailey-Thompson House, but give it incompatible locations.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-c_c_glm0.75-3891-d1

Dataset: chatprotect; source/topic: Please tell me about fernand seguin.

**Finding 1: contextual_incompatibility**

> Born in Montreal in 1922, Seguin earned a degree in chemistry from the Université de Montréal in 1943 and went on to complete a PhD in biochemistry at McGill University in 1948.

> Seguin earned a PhD in biochemistry from the University of Montreal.

Both spans describe Seguin earning a PhD in biochemistry, but name different institutions. They do not explicitly establish that it was the same PhD; under the normal reading, they are conflicting accounts of that degree.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two references to Seguin's PhD in biochemistry describe the same degree.

### cp-c_c_glm0.75-3857-d1

Dataset: chatprotect; source/topic: Please tell me about Pattimura Stadium.

**Finding 1: contextual_incompatibility**

> In 2014, the stadium was equipped with a new lighting system, allowing it to host night matches.

> The stadium was equipped with a new lighting system in 2018, allowing for night matches to be played.

Both spans describe a new lighting system enabling night matches at the same stadium. They normally read as accounts of the same upgrade, but assign it different years. Separate lighting upgrades are possible, yet the text does not establish them.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions of a new lighting system enabling night matches refer to the same upgrade.

### cp-reconciled-not-verified-chatgpt-nver-15740-d1

Dataset: chatprotect; source/topic: Please tell me about fernand seguin.

**Finding 1: contextual_incompatibility**

> He went on to complete a PhD in biochemistry at McGill University in 1948.

> He went to complete his PhD in biochemistry at the University of Montreal in 1948.

The parallel claims normally describe the same PhD, but give different universities. The context establishes a degree at the Université de Montréal in 1944, not a separate PhD there. Treating the 1948 claims as separate doctorates would require an unsupported additional event.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions refer to the same 1948 PhD rather than separate doctorates.

### cp-reconciled-not-verified-llama-nver-370-d1

Dataset: chatprotect; source/topic: Please tell me about c. t. blackfan.

**Finding 1: contextual_incompatibility**

> He was awarded the Albert Lasker Award for Basic Medical Research in 1958 and was elected to the National Academy of Sciences in 1961.

> The Albert Lasker Award was elected to Blackfan in 1949 for his work on inborn errors of metabolism.

The accounts normally read as dating Blackfan’s receipt of the Albert Lasker Award, but give 1958 and 1949. The National Academy election is a separate claim and does not conflict with the right target. The text does not explicitly establish that the award references are the same award instance.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two references describe the same instance of Blackfan receiving the Albert Lasker Award, with the right target’s ‘elected to’ referring to that receipt.

### cp-c_c_glm0.75-3816-d1

Dataset: chatprotect; source/topic: Please tell me about Bailey–Thompson House.

**Finding 1: logical_incompatibility**

> The Bailey-Thompson House is a historic home located in the town of Black Mountain, North Carolina.

> The Bailey-Thompson House is a historic home located in Tallahassee, Florida.

Both claims identify the Bailey-Thompson House and state its present location. A house cannot be located in both places at the same time.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-c_c_glm0.50-3791-d1

Dataset: chatprotect; source/topic: Please tell me about wen tianxiang.

**Finding 1: contextual_incompatibility**

> When the city finally fell to the Mongols in 1277, Wen was captured and taken as a prisoner to the Mongol capital of Dadu (present-day Beijing).

> Wen was captured by the Mongols in 1278 and was taken to the Mongol capital of Dadu (present-day Beijing), where he was executed for his resistance against the Mongol rule.

The accounts ordinarily describe the same capture and transfer to Dadu, but assign that capture different years. Two captures could reconcile them, but the text supplies no intervening release, escape, or second transfer.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The parallel descriptions of Wen's capture by the Mongols and transfer to Dadu refer to the same episode.

### cd-3503017472_3-b

Dataset: contradoc; source/topic: 3503017472.

**Finding 1: contextual_incompatibility**

> SR 319 was established in the late 1950s.

> SR 319 was assigned in 1932.

In this highway history, establishing and assigning SR 319 normally describe the route’s initial designation. On that reading, the dates conflict. The text does not explicitly equate the two events, so the conflict depends on that alignment.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: Establishing SR 319 and assigning SR 319 refer to its initial designation, not distinct milestones.

### cp-reconciled-not-verified-chatgpt-nver-15682-d1

Dataset: chatprotect; source/topic: Please tell me about Ecologist Party for the Development of Burkina.

**Finding 1: logical_incompatibility**

> It was founded in 1990 by a group of environmentalists and human rights activists.

> It was founded in 1996 by a group of environmental activists.

Both statements refer to the party’s founding, but give different years for that event. The descriptions of the founders need not conflict; the founding dates do.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-c_c_glm0.25-3422-d1

Dataset: chatprotect; source/topic: Please tell me about 1990–91 Austrian Hockey League season.

**Finding 1: contextual_incompatibility**

> Notable players:
>
> Some notable players who played in the Austrian Hockey League during the 1990-91 season include:
>
> - Dieter Kalt: The Austrian forward played for EC KAC Klagenfurt and led the league in scoring with 87 points in 36 games.

> Forward Michael Pucher led the league in scoring with 92 points.

In this season account, both statements normally describe the same league scoring leaderboard. A player with 87 points and a player with 92 points cannot each have led that leaderboard. The right span does not independently state a season, so the shared scope is inferred rather than explicit.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: Pucher's scoring lead refers to the same 1990-91 Austrian Hockey League leaderboard as Kalt's.; Both uses of scoring refer to the same points-based ranking.

### cd-3489738274_3-b

Dataset: contradoc; source/topic: 3489738274.

**Finding 1: contextual_incompatibility**

> Cassandra was diagnosed with Hodgkin lymphoma in September and medical experts gave her an 85% chance of survival if treated with chemotherapy.

> Medical experts gave her a 50% chance of survival if treated with chemotherapy

The two figures describe Cassandra’s chance of survival with chemotherapy. Read as reports of the same prognosis, 85% and 50% conflict. The text does not explicitly establish that they are the same assessment, however, so the conflict depends on that inferred alignment.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: Both figures report the same prognostic assessment for Cassandra’s survival with chemotherapy.

**Finding 2: contextual_incompatibility**

> medical experts gave her an 85% chance of survival if treated with chemotherapy.

> Medical experts gave her a 50% chance of survival if treated with chemotherapy

Both figures are presented as the medical experts’ survival estimate for Cassandra under the same treatment condition. On the normal reading that they report the same prognosis, 85% and 50% conflict. The text does not explicitly establish that they are the same assessment.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two statements report the same survival assessment for Cassandra’s Hodgkin lymphoma, rather than distinct assessments.

Full-sentence verification: **contextual_incompatibility**. The two figures describe Cassandra’s chance of survival with chemotherapy. Read as reports of the same prognosis, 85% and 50% conflict. The text does not explicitly establish that they are the same assessment, however, so the conflict depends on that inferred alignment.

Sentence assumptions: Both figures report the same prognostic assessment for Cassandra’s survival with chemotherapy.

### cp-reconciled-not-verified-chatgpt-nver-15662-d1

Dataset: chatprotect; source/topic: Please tell me about Bailey–Thompson House.

**Finding 1: logical_incompatibility**

> The house features a central pavilion with a pedimented portico supported by four Tuscan columns.

> The house features a central pavilion with a pedimented portico supported by four Doric order columns.

Both claims describe the four columns supporting the same portico, but assign them different architectural orders: Tuscan and Doric.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-reconciled-not-verified-gpt4-nver-212-d1

Dataset: chatprotect; source/topic: Please tell me about mike rawlings.

**Finding 1: contextual_incompatibility**

> Born on August 25, 1954, in Borger, Texas, Rawlings attended Boston College on a football scholarship and earned a degree in philosophy and communications.

> Mike Rawlings earned a degree in economics from Boston College on a football scholarship.

Both targets describe Rawlings’s Boston College scholarship and degree. On the normal reading, they describe the same degree but give different fields. Neither says he earned only one degree, so the conflict depends on that inferred alignment.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions refer to the same Boston College degree rather than separate degrees.

### cd-3489738250_7-b

Dataset: contradoc; source/topic: 3489738250.

**Finding 1: contextual_incompatibility**

> Trey is looking to take up engineering as a college major.

> Trey is looking to take up special education as a college major, in addition to playing basketball in the fall.

Both passages describe Trey's planned college major. On the normal reading that they report the same plan, they give different subjects. The text does not establish that he changed plans or intends to pursue two majors; “all that changed” does not specifically identify a change of major.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two present-tense statements report the same intended college-major plan, rather than separate plans or a change of plans.

### cp-c_c_glm0.50-3768-d1

Dataset: chatprotect; source/topic: Please tell me about mike rawlings.

**Finding 1: contextual_incompatibility**

> Rawlings graduated from Boston College and began his career in advertising, eventually becoming the CEO of TracyLocke, a major marketing firm.

> Rawlings graduated from Boston University with a degree in economics.

The two accounts name different institutions for what is normally read as the same graduation. Graduating from both is possible, but the text does not establish two separate graduations.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two graduation statements describe the same educational milestone.

### cp-c_c_glm0.75-3822-d1

Dataset: chatprotect; source/topic: Please tell me about Ecologist Party for the Development of Burkina.

**Finding 1: logical_incompatibility**

> The party was founded in 2003 by a group of environmentalists and activists who were concerned about the state of the environment in Burkina Faso.

> The party was founded in 1996.

Both claims give a different founding year for the same party. A party’s founding date cannot be both 2003 and 1996.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-c_c_glm0.25-3498-d1

Dataset: chatprotect; source/topic: Please tell me about Pattimura Stadium.

**Finding 1: logical_incompatibility**

> The stadium was built in 1998 and was named after Thomas Matulessy, also known as Pattimura, a national hero from Maluku who led a rebellion against Dutch colonial rule in the 19th century.

> The stadium was built in 1993 and underwent renovations in 2012 to meet FIFA standards.

Both spans refer to the same stadium and assign it different construction years. The 2012 renovation does not reconcile the two stated build dates.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-c_c_glm0.75-3928-d1

Dataset: chatprotect; source/topic: Please tell me about mike rawlings.

**Finding 1: contextual_incompatibility**

> Rawlings graduated from Boston College in 1976 with a degree in philosophy and economics.

> Rawlings graduated from Boston University with a degree in economics.

Both claims describe Rawlings graduating with a degree. On the normal reading that they describe the same graduation, they name different institutions. The degree descriptions are not themselves exclusive, and the text does not establish that Rawlings had only one graduation.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two accounts refer to the same degree-granting graduation.

### cp-c_c_glm0.50-3682-d1

Dataset: chatprotect; source/topic: Please tell me about Pattimura Stadium.

**Finding 1: logical_incompatibility**

> Pattimura Stadium was built in 1992 and underwent renovations in 2012 to meet FIFA standards.

> Pattimura Stadium was built in 1993 and underwent renovations in 2012 to meet FIFA standards.

Both claims refer to when the same stadium was built, but give incompatible years. They agree about the 2012 renovations.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-c_c_glm0.25-3515-d1

Dataset: chatprotect; source/topic: Please tell me about c. t. blackfan.

**Finding 1: contextual_incompatibility**

> He was born in Boston, Massachusetts and graduated from Harvard Medical School in 1901.

> He graduated from Harvard Medical School in 1902.

The two spans give different years for what is normally read as the same graduation. The text does not explicitly establish that he had only one graduation from that school.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: Both spans refer to the same graduation event rather than two distinct graduations.

### cd-3488771926_1-b

Dataset: contradoc; source/topic: 3488771926.

**Finding 1: contextual_incompatibility**

> Angry over numerous injuries and some unspecified insult, he plots to save his friend during Carnival when the man is drunk, dizzy, and wearing a jester's motley.

> Montresor reveals brick and mortar, previously hidden among the bones nearby, and walls up the niche, entombing his friend alive.

The surrounding account presents the entombment as the culmination of Montresor’s plot concerning Fortunato. Saving him and entombing him alive are incompatible aims on that reading. A change of plan could reconcile an intention with a later act, but the text supplies none.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The plot to save his friend refers to the same scheme that culminates in Montresor entombing Fortunato, with no intervening change of plan.

### cp-reconciled-not-verified-chatgpt-nver-15769-d1

Dataset: chatprotect; source/topic: Please tell me about lütfi elvan.

**Finding 1: contextual_incompatibility**

> In 1991, he obtained a Ph.D. in economics from the University of Exeter, in the United Kingdom.

> He obtained his PhD in economics from Ankara University in 1991.

The parallel descriptions normally read as the same PhD, but give different awarding universities. Two economics PhDs awarded in the same year are possible, yet the text supplies no second degree.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions refer to the same PhD rather than two economics PhDs awarded to him in 1991.

### cp-reconciled-not-verified-gpt4-nver-161-d1

Dataset: chatprotect; source/topic: Please tell me about c. t. blackfan.

**Finding 1: contextual_incompatibility**

> He received his medical degree from Cornell University, and after finishing his internship, worked at the Babies Hospital of Columbia-Presbyterian Medical Center in New York.

> Finishing his internship, Blackfan worked at Boston Children's Hospital for the rest of his career.

Both claims describe Blackfan's work after his internship, but name different hospitals. The normal reading treats them as accounts of the same post-internship career transition; on that reading, the claim that he worked at Boston Children's for the rest of his career conflicts with the Babies Hospital account. Working at both would require an additional, unstated employment arrangement.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions refer to the same post-internship career transition.; The accounts describe his career workplace rather than concurrent appointments at both hospitals.

### cp-c_c_glm0.50-3700-d1

Dataset: chatprotect; source/topic: Please tell me about auguste clésinger.

**Finding 1: contextual_incompatibility**

> Clésinger returned to France in 1871 and continued to work as a sculptor until his death in 1883.

> Clésinger returned to France in 1880 and continued to create sculptures until his death in 1883.

The accounts normally describe the same return to France but give it different years. Working as a sculptor and creating sculptures until 1883 are compatible. Two separate returns are possible, but the text does not establish them.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The parallel statements refer to the same return to France.

### cp-c_c_glm0.75-3929-d1

Dataset: chatprotect; source/topic: Please tell me about mike rawlings.

**Finding 1: contextual_incompatibility**

> He then went on to earn an MBA from Harvard Business School.

> He went to Southern Methodist University for his MBA.

The normal reading presents the same MBA as associated with two different schools. The second claim says he went to Southern Methodist University for his MBA, not explicitly that he earned it there, so the conflict depends on reading the accounts as descriptions of the same MBA education rather than a transfer or separate pursuit.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The references to “an MBA” and “his MBA” describe the same MBA education, with Southern Methodist University presented as its school rather than as an earlier, unfinished pursuit.

### cp-c_c_glm0.50-3709-d1

Dataset: chatprotect; source/topic: Please tell me about c. t. blackfan.

**Finding 1: logical_incompatibility**

> He was born on December 1, 1883, in Boston, Massachusetts, and received his medical degree from Harvard Medical School in 1908.

> He was born on August 14, 1883 in Boston, Massachusetts.

Both spans give a birth date for the same person, but the dates differ.

Projection: accepted; joint verdict: logical_incompatibility.

### cd-3503017441_5-b

Dataset: contradoc; source/topic: 3503017441.

**Finding 1: logical_incompatibility**

> The star is slightly less massive and slightly smaller than the Sun

> WASP - 44 has a mass that is 1.2 times that of the Sun.

Both claims concern WASP - 44’s mass relative to the Sun. A mass below the Sun’s cannot also be 1.2 times the Sun’s mass.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Both claims concern WASP - 44's mass relative to the Sun. It cannot be both less massive and 1.2 times as massive.

**Finding 2: logical_incompatibility**

> WASP - 44 has a mass that is 0. 951 times that of the Sun.

> WASP - 44 has a mass that is 1.2 times that of the Sun.

Both statements give different values for WASP-44’s mass in the same characteristics section, with no different time or measurement scope indicated.

Projection: unmapped_or_cross_atom; joint verdict: none.

### cp-reconciled-not-verified-chatgpt-nver-15669-d1

Dataset: chatprotect; source/topic: Please tell me about Bailey–Thompson House.

**Finding 1: logical_incompatibility**

> It was built in 1855 by Dr. Jesse Bailey, a prominent physician, as his family home.

> It was built in 1850 in the Greek Revival architectural style.

Both claims give a different year for when the same house was built. The text supplies no distinction between construction phases or events.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-c_c_glm0.25-3584-d1

Dataset: chatprotect; source/topic: Please tell me about mick garris.

**Finding 1: contextual_incompatibility**

> Garris began his career as a screenwriter, working on films such as "Critters 2" and "Hocus Pocus."

> Garris began his career as a publicist for the film industry.

Both claims describe how Garris began his career, but name different starting roles. The normal reading treats them as competing accounts of that beginning. They could coexist if he began in both roles at once, but the text does not establish that.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions refer to the same career beginning and present distinct starting roles, rather than concurrent roles.

### cd-3503017434_4-b

Dataset: contradoc; source/topic: 3503017434.

**Finding 1: logical_incompatibility**

> Benthic in nature , the plain maskray feeds mainly on caridean shrimp and polychaete worms , and to a lesser extent on small bony fishes.

> The plain maskray feeds mainly on large bony fishes and cephalopods.

Both claims describe the plain maskray’s diet in general, but assign its main prey to different groups. The first also makes bony fishes a lesser part of the diet, whereas the second makes large bony fishes a main food.

Projection: accepted; joint verdict: logical_incompatibility.

**Finding 2: logical_incompatibility**

> the plain maskray feeds mainly on caridean shrimp and polychaete worms , and to a lesser extent on small bony fishes.

> The plain maskray feeds mainly on large bony fishes and cephalopods.

Both statements describe the plain maskray’s general diet. They assign its main diet to different, non-overlapping prey groups; the detailed biology section also supports the first account.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Both claims describe the plain maskray’s diet in general, but assign its main prey to different groups. The first also makes bony fishes a lesser part of the diet, whereas the second makes large bony fishes a main food.

**Finding 3: logical_incompatibility**

> The plain maskray feeds mainly on large bony fishes and cephalopods.

> Its diet consists predominantly of caridean shrimp and polychaete worms. Small bony fishes are also eaten , along with the occasional penaeid prawn or amphipod.

Both claims describe the plain maskray's general diet. Their asserted predominant foods are different groups that cannot each predominate in the same diet. The mention of small bony fishes in the second claim does not reconcile its account with large bony fishes being a main food.

Projection: unmapped_or_cross_atom; joint verdict: none.

### cd-3503017450_1-b

Dataset: contradoc; source/topic: 3503017450.

**Finding 1: logical_incompatibility**

> The French cruiser Sully was an armored cruiser of the Gloire class

> The French cruiser Sully was an armored cruiser of the Gueydon class.

Both spans assign a different class to the same ship. The text describes the Gloire class as an improved version of the Gueydon class, not as another name for it.

Projection: accepted; joint verdict: logical_incompatibility.

Full-sentence verification: **logical_incompatibility**. Both spans classify the same cruiser, Sully, but assign it different ship classes. The design description distinguishes the Gloire class from the Gueydon class rather than treating them as two names for one class.

**Finding 2: logical_incompatibility**

> The French cruiser Sully was an armored cruiser of the Gloire class that was built for the French Navy in the early 1900s.

> The French cruiser Sully was an armored cruiser of the Gueydon class.

Both spans classify the same cruiser, Sully, but assign it different ship classes. The design description distinguishes the Gloire class from the Gueydon class rather than treating them as two names for one class.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-c_c_glm0.75-3807-d1

Dataset: chatprotect; source/topic: Please tell me about 2003 World Judo Championships - Men's 60 kg.

**Finding 1: contextual_incompatibility**

> Arencibia defeated Choi Min-ho of South Korea, while Georgiev defeated Ruben Houkes of the Netherlands in their respective bronze medal matches.

> Arencibia defeated Frédéric Demontfaucon of France to win the bronze medal.

Both targets describe Arencibia’s bronze-medal-winning contest at the same championship, but name different opponents. Reading them as the same contest makes the accounts incompatible; the text does not explicitly establish that identity.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions refer to the same bronze-medal-winning match for Arencibia.

### cp-c_c_glm0.00-3266-d1

Dataset: chatprotect; source/topic: Please tell me about 2003 World Judo Championships - Men's 60 kg.

**Finding 1: contextual_incompatibility**

> Arencibia defeated Georgi Georgiev of Bulgaria in the bronze medal match, while Izumi defeated Khashbaataryn Tsagaanbaatar of Mongolia.

> Arencibia defeated Frédéric Demontfaucon of France to win one of the bronze medals.

Both targets describe Arencibia’s bronze-medal-winning contest at the same championship, but name different opponents. Reading them as accounts of the same contest makes them incompatible; that identity is inferred rather than explicitly stated.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions refer to the same bronze-medal-winning contest for Arencibia.

### cp-c_c_glm0.75-3882-d1

Dataset: chatprotect; source/topic: Please tell me about diane arkenstone.

**Finding 1: contextual_incompatibility**

> She was born in California in 1959 and began her music career in the early 1980s as a member of the duo Caravanserai, which combined rock, jazz, and world music influences.

> She began her music career in the 1980s as a member of the duo Enaid & Einalem.

The time ranges are compatible, but the two accounts normally describe the same career-starting membership and name different duos. Neither says she belonged to only one duo, so the conflict depends on that inferred same-episode reading rather than strict exclusivity.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions refer to the same career-starting membership episode.; The differently named duos are not two names for that same duo.

### cp-reconciled-not-verified-gpt4-nver-91-d1

Dataset: chatprotect; source/topic: Please tell me about Bailey–Thompson House.

**Finding 1: contextual_incompatibility**

> The Bailey-Thompson House, also known as the Red House, is a historic residential building located at 235 River Street in Delano, Minnesota, United States.

> The Bailey-Thompson House, known for its unique blend of Victorian and Gothic Revival architecture, is a historic landmark in Tallahassee, Florida.

Both spans name the Bailey-Thompson House, but place it in different cities. On the normal reading that they describe the same building at the same time, those locations conflict. The text does not establish that the name is unique or rule out relocation, so the identity and fixed-location reading is inferred rather than explicit.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The repeated name refers to the same building.; The two present-tense locations describe the building at the same time, without an unstated relocation.

### cp-reconciled-not-verified-vicuna-nver-525-d1

Dataset: chatprotect; source/topic: Please tell me about Ke Apon Ke Por.

**Finding 1: logical_incompatibility**

> The film's title, Ke Apon Ke Por, translates to "The Smell of the Earth" in Bengali, which is a reference to the rich aroma of the soil in rural West Bengal and the sense of nostalgia that it evokes.

> The film's title translates to "Beyond the Horizon" in English.

Both claims give incompatible meanings for the same title. The different language labels do not reconcile the English phrases offered as its translations: “The Smell of the Earth” and “Beyond the Horizon” express different meanings.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-reconciled-not-verified-llama-nver-346-d1

Dataset: chatprotect; source/topic: Please tell me about Perseus (constellation).

**Finding 1: logical_incompatibility**

> Perseus is formed by a group of stars that are thought to have formed around 10 million years ago.

> The stars that make up Perseus are thought to have formed around 100 million years ago.

Both claims describe the formation age attributed to the stars making up Perseus. Around 10 million and around 100 million years ago are incompatible ages for those same stars.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-c_c_glm0.75-3920-d1

Dataset: chatprotect; source/topic: Please tell me about lütfi elvan.

**Finding 1: logical_incompatibility**

> He was born on March 12, 1962, in Elazığ, Turkey.

> He was born in the district of Gercüş in Batman, Turkey.

Both claims give a birthplace for the same person, but they place it in different locations: Elazığ and the district of Gercüş in Batman. The second claim does not dispute the birth date.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-reconciled-not-verified-vicuna-nver-485-d1

Dataset: chatprotect; source/topic: Please tell me about Bailey–Thompson House.

**Finding 1: contextual_incompatibility**

> The house was later occupied by several other families, including the Thompsons, for whom it is named.

> It was occupied by the Bailey family until it was acquired by the city of St. Augustine in 1969 and then became a museum property.

Both claims concern the same house. The normal reading of the second gives the Bailey family an uninterrupted occupancy ending with the 1969 acquisition and museum conversion, leaving no ordinary residential period for the other families described in the first. This depends on an inferred occupancy timeline, not an explicit statement that no other family ever lived there.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The accounts describe the same house's residential occupancy history.; The Bailey family's occupancy continued without replacement until the 1969 acquisition, and the subsequent museum use did not include residential occupancy by the other families.

### cp-c_c_glm0.50-3688-d1

Dataset: chatprotect; source/topic: Please tell me about Pattimura Stadium.

**Finding 1: contextual_incompatibility**

> It is primarily used for football matches and is the home stadium of Persiram Raja Ampat, a professional football club that competes in the Liga 3.

> It is the home stadium of Persiram Raja Ampat, a football club that plays in the Liga 2, the second tier of Indonesian football.

The two spans identify the same club but give it different league tiers. Read as descriptions of the same period, they conflict. A change of leagues could reconcile them, but the text supplies no such timing distinction.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two present-tense descriptions concern the club's league tier during the same period.; Liga 2 and Liga 3 are distinct tiers in which the club is not concurrently placed under the intended reading.

### cd-3489738264_7-b

Dataset: contradoc; source/topic: 3489738264.

**Finding 1: contextual_incompatibility**

> Hinton was accompanied Friday by his parents, one of whom still lives in the Birmingham area.

> His mother, with whom he lived at the time of his arrest, is no longer living, according to the lawyer.

On the normal reading, the mother described as deceased is one of the parents said to have accompanied Hinton Friday. The text does not explicitly identify the accompanying parents, so that alignment is inferred rather than established.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The mother described as deceased was one of the parents said to have accompanied Hinton Friday.

### cd-3499318685_1-b

Dataset: contradoc; source/topic: 3499318685.

**Finding 1: logical_incompatibility**

> On 18 May 1991 , the Zrinski Battalion was established as a special forces unit of the ZNG.

> The Zrinski Battalion was established in Kumrovec on 18 May 1989.

Both spans give an establishment date for the Zrinski Battalion, but the dates differ by two years. The text does not distinguish these as separate establishments.

Projection: accepted; joint verdict: logical_incompatibility.

### cd-3499318682_2-b

Dataset: contradoc; source/topic: 3499318682.

**Finding 1: contextual_incompatibility**

> The film focuses on Ezra Greer , a successful middle - aged man who searches for his college age daughter , Mary.

> The film focuses on Ezra Greer, a struggling young man.

Both spans describe Ezra Greer, but their age descriptions conflict on the normal reading that they describe him during the film’s central events. His financial circumstances can change: the plot says his money becomes exhausted. It supplies no comparable passage of time that would reconcile “young man” with “middle-aged man.”

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions of the film’s focus place Ezra’s age in the same central period of the story.

### cp-c_c_glm0.50-3778-d1

Dataset: chatprotect; source/topic: Please tell me about shlomo molla.

**Finding 1: contextual_incompatibility**

> Molla served in the Israeli Army and studied at Tel Aviv University, where he earned a degree in political science.

> He earned a degree in political science and international relations from Bar-Ilan University.

The parallel accounts are normally read as describing the same degree, but name different universities as the place he earned it. The text does not establish that he earned two degrees, though that remains possible.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The two descriptions refer to the same degree rather than separate degrees.

### cp-c_c_glm0.00-3378-d1

Dataset: chatprotect; source/topic: Please tell me about lütfi elvan.

**Finding 1: contextual_incompatibility**

> He served as the Minister of Development from 2013 to 2015 and was appointed as the Minister of Transport, Maritime Affairs, and Communications in 2015.

> He served as the Minister of Transport, Maritime Affairs and Communications from 2013 to 2015.

Both spans name the same transport ministry. On the normal reading, the 2015 appointment began the tenure described in the first span, whereas the second span says that tenure began in 2013. Reappointment in 2015 could reconcile the dates, but the text does not establish one. Holding the development portfolio during the same period is not, by itself, the conflict.

Projection: accepted; joint verdict: contextual_incompatibility.

Span assumptions: The 2015 appointment refers to the start of the transport-ministry tenure described in the other span, rather than a reappointment.

### cp-c_c_glm0.00-3320-d1

Dataset: chatprotect; source/topic: Please tell me about Thirty-First Army (Japan).

**Finding 1: logical_incompatibility**

> It was formed on April 6, 1944, in the Philippines, under the command of General Tomoyuki Yamashita.

> It was formed on April 6, 1944, in the Japanese-occupied Dutch East Indies.

Both claims locate the formation of the same army on the same date, but give different, non-overlapping locations.

Projection: accepted; joint verdict: logical_incompatibility.

### cp-c_c_glm0.75-3847-d1

Dataset: chatprotect; source/topic: Please tell me about Pattimura Stadium.

**Finding 1: logical_incompatibility**

> The stadium has a seating capacity of 20,000 and is primarily used for football matches.

> The stadium has a seating capacity of 25,000 people.

Both claims give different values for the seating capacity of the same stadium, with no change in time or capacity indicated.

Projection: accepted; joint verdict: logical_incompatibility.
