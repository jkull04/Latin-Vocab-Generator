"""
Latin Morphological Analysis Module

This module provides comprehensive morphological analysis capabilities for Latin words
to improve POS prediction and vocabulary selection.
"""

import re
from typing import Dict, List, Set, Tuple, Optional, NamedTuple
from dataclasses import dataclass


@dataclass
class MorphologicalAnalysis:
    """Result of morphological analysis of a Latin word."""
    predicted_pos: str
    confidence: float  # 0.0 to 1.0
    endings_found: List[str]
    stem_patterns: List[str]
    inflection_type: Optional[str]
    supporting_evidence: List[str]


class LatinMorphologyAnalyzer:
    """Advanced morphological analyzer for Latin words."""
    
    def __init__(self):
        self._init_patterns()
    
    def _init_patterns(self):
        """Initialize morphological patterns for Latin."""
        
        # Comprehensive noun endings by declension
        self.noun_patterns = {
            # 1st declension (mostly feminine)
            '1st_decl': {
                'endings': ['a', 'ae', 'ae', 'am', 'ā', 'ae', 'ārum', 'īs', 'ās', 'īs'],
                'stems': [r'[aeiou].*a$', r'.*ia$', r'.*ria$'],
                'gender_hints': {'f': 0.9, 'm': 0.1},
                'confidence': 0.85
            },
            # 2nd declension (mostly masculine/neuter)
            '2nd_decl_masc': {
                'endings': ['us', 'ī', 'ō', 'um', 'ō', 'ī', 'ōrum', 'īs', 'ōs', 'īs'],
                'stems': [r'.*us$', r'.*ius$', r'.*eus$'],
                'gender_hints': {'m': 0.8, 'n': 0.2},
                'confidence': 0.9
            },
            '2nd_decl_neut': {
                'endings': ['um', 'ī', 'ō', 'um', 'ō', 'a', 'ōrum', 'īs', 'a', 'īs'],
                'stems': [r'.*um$', r'.*ium$'],
                'gender_hints': {'n': 0.95, 'm': 0.05},
                'confidence': 0.9
            },
            # Enhanced 2nd declension ablative detection (for numero-type words)
            '2nd_decl_ablative': {
                'endings': ['o', 'ō'],
                'stems': [r'.*[bcdfghjklmnpqrstvwxyz]o$'],  # Consonant + o (likely noun ablative)
                'context_clues': ['long_word'],  # Words > 4 chars ending in -o more likely noun
                'gender_hints': {'m': 0.7, 'n': 0.3},
                'confidence': 0.8
            },
            # 3rd declension (mixed) - enhanced patterns
            '3rd_decl': {
                'endings': ['is', 'is', 'ī', 'em', 'e', 'ēs', 'um', 'ibus', 'ēs', 'ibus'],
                'stems': [r'.*is$', r'.*es$', r'.*s$', r'.*r$', r'.*l$', r'.*n$'],
                'gender_hints': {'m': 0.4, 'f': 0.4, 'n': 0.2},
                'confidence': 0.7
            },
            # Enhanced 3rd declension ablative (for tempore-type words)
            '3rd_decl_ablative': {
                'endings': ['e', 'ē'],
                'stems': [r'.*[bcdfghjklmnpqrstvwxyz]e$', r'.*ore$', r'.*ine$', r'.*ane$'],  # Common 3rd decl ablative patterns
                'context_clues': ['ablative_stem'],
                'gender_hints': {'m': 0.4, 'f': 0.4, 'n': 0.2},
                'confidence': 0.85  # Higher confidence for ablative detection
            },
            # 4th declension
            '4th_decl': {
                'endings': ['us', 'ūs', 'uī', 'um', 'ū', 'ūs', 'uum', 'ibus', 'ūs', 'ibus'],
                'stems': [r'.*us$'],
                'gender_hints': {'m': 0.8, 'n': 0.2},
                'confidence': 0.8
            },
            # 5th declension
            '5th_decl': {
                'endings': ['ēs', 'eī', 'eī', 'em', 'ē', 'ēs', 'ērum', 'ēbus', 'ēs', 'ēbus'],
                'stems': [r'.*ēs$'],
                'gender_hints': {'f': 0.9, 'm': 0.1},
                'confidence': 0.75
            },
            # Specific noun patterns for common words (EXPANDED)
            'common_nouns': {
                'words': ['numero', 'tempore', 'nomine', 'ordine', 'margine', 'homine', 'lumine', 'flamine', 'crimine', 'numine', 'agmine', 'tegmine', 'pater', 'patris', 'mater', 'matris', 'frater', 'fratris', 'iter', 'itineris', 'dies', 'diei', 'manus', 'manuum', 'cornu', 'cornua', 'genus', 'generis', 'opus', 'operis', 'corpus', 'corporis', 'tempus', 'temporis'],
                'confidence': 0.95
            },
            # 5th declension specific patterns
            '5th_decl_alt': {
                'endings': ['es', 'ei', 'em', 'e', 'ebus'],
                'stems': [r'.*ies$', r'.*iei$'],
                'context_clues': ['fifth_declension'],
                'gender_hints': {'f': 0.9, 'm': 0.1},
                'confidence': 0.85
            }
        }
        
        # Comprehensive verb endings by conjugation
        self.verb_patterns = {
            # 1st conjugation (-are)
            '1st_conj': {
                'infinitive': ['are', 'āre'],
                'present_stems': [r'.*[aā]$'],
                'endings': ['o', 'ō', 'as', 'ās', 'at', 'amus', 'āmus', 'atis', 'ātis', 'ant'],
                'perfect_stems': [r'.*āv', r'.*āt'],
                'confidence': 0.9
            },
            # 2nd conjugation (-ēre)
            '2nd_conj': {
                'infinitive': ['ere', 'ēre'],
                'present_stems': [r'.*[eē]$'],
                'endings': ['eo', 'eō', 'es', 'ēs', 'et', 'emus', 'ēmus', 'etis', 'ētis', 'ent'],
                'perfect_stems': [r'.*u', r'.*s'],
                'confidence': 0.85
            },
            # 3rd conjugation (-ere)
            '3rd_conj': {
                'infinitive': ['ere'],
                'present_stems': [r'.*[iī]$', r'.*[eu]$'],
                'endings': ['o', 'ō', 'is', 'it', 'imus', 'itis', 'unt'],
                'perfect_stems': [r'.*[sxt]'],
                'confidence': 0.8
            },
            # 3rd conjugation -io (-ere but with -io)
            '3rd_io_conj': {
                'infinitive': ['ere'],
                'present_stems': [r'.*i$'],
                'endings': ['io', 'iō', 'is', 'it', 'imus', 'itis', 'iunt'],
                'confidence': 0.8
            },
            # 4th conjugation (-īre)
            '4th_conj': {
                'infinitive': ['ire', 'īre'],
                'present_stems': [r'.*[iī]$'],
                'endings': ['io', 'iō', 'is', 'īs', 'it', 'īt', 'imus', 'īmus', 'itis', 'ītis', 'iunt'],
                'perfect_stems': [r'.*īv', r'.*īt'],
                'confidence': 0.85
            },
            # Common verb forms (specific high-confidence matches) - EXPANDED
            'common_verbs': {
                'words': ['amo', 'amas', 'amat', 'amamus', 'amatis', 'amant', 'video', 'vides', 'videt', 'videmus', 'videtis', 'vident', 'audio', 'audis', 'audit', 'audimus', 'auditis', 'audiunt', 'dico', 'dicis', 'dicit', 'dicimus', 'dicitis', 'dicunt', 'facio', 'facis', 'facit', 'facimus', 'facitis', 'faciunt', 'fero', 'fers', 'fert', 'ferimus', 'fertis', 'ferunt', 'curro', 'curris', 'currit', 'currimus', 'curritis', 'currunt'],
                'confidence': 0.95
            }
        }
        
        # Adjective patterns
        self.adjective_patterns = {
            # 1st/2nd declension adjectives (bonus, bona, bonum)
            '1st_2nd_decl': {
                'endings': ['us', 'a', 'um', 'ī', 'ae', 'ōrum', 'ārum', 'o', 'ō', 'am', 'os', 'ōs', 'as', 'ās'],
                'patterns': [r'.*us$', r'.*a$', r'.*um$'],
                'confidence': 0.85
            },
            # 3rd declension adjectives (one termination: audax) - ENHANCED
            '3rd_one_term': {
                'endings': ['is', 'e', 'ium', 'ibus', 'em', 'ēs'],
                'patterns': [r'.*[aeiou]x$', r'.*[bcdfghjklmnpqrstvwyz]ax$', r'.*[bcdfghjklmnpqrstvwyz]ox$', r'.*[bcdfghjklmnpqrstvwyz]ex$'],  # Enhanced -x patterns
                'high_confidence_patterns': [r'.*dax$', r'.*pax$', r'.*lax$', r'.*max$', r'.*vex$', r'.*lex$'],  # Very likely adjectives
                'confidence': 0.85  # Increased confidence
            },
            # 3rd declension adjectives (two terminations: fortis, forte)
            '3rd_two_term': {
                'endings': ['is', 'e', 'ium', 'ibus'],
                'patterns': [r'.*is$', r'.*e$'],
                'confidence': 0.75
            },
            # 3rd declension adjectives (three terminations: celer, celeris, celere)
            '3rd_three_term': {
                'endings': ['is', 'e', 'er', 'ium', 'ibus'],
                'patterns': [r'.*er$', r'.*is$', r'.*e$'],
                'confidence': 0.8
            },
            # Common adjectives (specific high-confidence matches) - EXPANDED
            'common_adjectives': {
                'words': ['bonus', 'bona', 'bonum', 'magnus', 'magna', 'magnum', 'parvus', 'parva', 'parvum', 'malus', 'mala', 'malum', 'novus', 'nova', 'novum', 'vetus', 'veteris', 'optimus', 'optima', 'optimum', 'pessimus', 'pessima', 'pessimum', 'maximus', 'maxima', 'maximum', 'minimus', 'minima', 'minimum', 'melior', 'melior', 'melius', 'peior', 'peior', 'peius', 'maior', 'maior', 'maius', 'minor', 'minor', 'minus', 'audax', 'audacis', 'ferox', 'ferocis', 'velox', 'velocis', 'capax', 'capacis', 'tenax', 'tenacis', 'facilis', 'facile', 'difficilis', 'difficile', 'fortis', 'forte', 'dulcis', 'dulce', 'gravis', 'grave', 'brevis', 'breve', 'primus', 'prima', 'primum'],
                'confidence': 0.95
            }
        }
        
        # Participle patterns - ENHANCED
        self.participle_patterns = {
            'present_active': {
                'endings': ['āns', 'antis', 'antī', 'antem', 'ante', 'antēs', 'antium', 'antibus', 'ans', 'ens', 'iens'],
                'patterns': [r'.*[aā]ns$', r'.*[aā]nt', r'.*ens$', r'.*iens$', r'.*[bcdfghjklmnpqrstvwyz]ans$'],  # Enhanced -ns patterns
                'high_confidence_words': ['amans', 'amantis', 'docens', 'docentis', 'legens', 'legentis', 'faciens', 'facientis', 'dicens', 'dicentis', 'veniens', 'venientis'],
                'confidence': 0.92  # Higher confidence
            },
            'perfect_passive': {
                'endings': ['us', 'a', 'um', 'ī', 'ae', 'ōrum', 'tus', 'ta', 'tum'],
                'patterns': [r'.*tus$', r'.*ta$', r'.*tum$', r'.*sus$', r'.*sa$', r'.*sum$'],
                'confidence': 0.85
            },
            'future_active': {
                'endings': ['ūrus', 'ūra', 'ūrum'],
                'patterns': [r'.*ūrus$', r'.*ūra$', r'.*ūrum$'],
                'confidence': 0.9
            },
            # Common participles (specific high-confidence matches)
            'common_participles': {
                'words': ['amans', 'docens', 'legens', 'faciens', 'dicens', 'veniens', 'currens', 'audiens', 'videns', 'sentiens', 'amatus', 'doctus', 'lectus', 'factus', 'dictus', 'ventus', 'cursus', 'auditus', 'visus', 'sensus'],
                'confidence': 0.95
            }
        }
        
        # Adverb patterns - FIXED to be less aggressive
        self.adverb_patterns = {
            'from_adjectives': {
                'endings': ['ē', 'iter', 'ter'],
                'patterns': [r'.*[eē]$', r'.*iter$'],  # Removed overly broad .*ter$ pattern
                'exclude_patterns': [r'^pater$', r'^mater$', r'^frater$', r'^iter$'],  # Exclude common nouns
                'confidence': 0.7
            },
            'irregular': {
                'words': ['bene', 'male', 'magnoperē', 'valdē', 'nunc', 'tunc', 'hodiē', 'celeriter', 'celeriter'],
                'confidence': 0.95
            },
            # Specific adverb patterns (high-confidence)
            'common_adverbs': {
                'words': ['celeriter', 'fortiter', 'breviter', 'faciliter', 'difficiliter', 'graviter', 'dulciter'],
                'confidence': 0.9
            }
        }
        
        # Preposition patterns
        self.preposition_patterns = {
            'common': {
                'words': ['ad', 'de', 'dē', 'ex', 'e', 'ē', 'in', 'cum', 'sine', 'per', 'inter', 'sub', 'super', 'ob', 'ab', 'a', 'ā', 'pro', 'contra', 'post', 'ante', 'trans', 'circum', 'mecum', 'tecum', 'secum', 'nobiscum', 'vobiscum'],
                'confidence': 0.95
            }
        }
        
        # Conjunction patterns
        self.conjunction_patterns = {
            'common': {
                'words': ['et', 'atque', 'ac', 'sed', 'autem', 'enim', 'igitur', 'ergo', 'tamen', 'quoque', 'que', 've', 'ne'],
                'confidence': 0.95
            }
        }
        
        # Pronoun patterns - EXPANDED
        self.pronoun_patterns = {
            'personal': {
                'words': ['ego', 'tu', 'is', 'ea', 'id', 'nos', 'vos', 'se', 'mei', 'tui', 'sui', 'nostri', 'vestri', 'mihi', 'tibi', 'sibi', 'nobis', 'vobis', 'me', 'te', 'eum', 'eam', 'eos', 'eas', 'eius', 'ei', 'eo', 'ea', 'eorum', 'earum', 'eis'],
                'confidence': 0.95
            },
            'demonstrative': {
                'words': ['hic', 'haec', 'hoc', 'ille', 'illa', 'illud', 'iste', 'ista', 'istud', 'ipse', 'ipsa', 'ipsum'],
                'confidence': 0.95
            },
            'relative': {
                'words': ['qui', 'quae', 'quod', 'cuius', 'cui', 'quem', 'quam', 'quo', 'qua', 'quos', 'quas', 'quibus', 'quorum', 'quarum'],
                'confidence': 0.95
            },
            'interrogative': {
                'words': ['quis', 'quid', 'qualis', 'quantus'],
                'confidence': 0.9
            },
            'indefinite': {
                'words': ['aliquis', 'aliquid', 'quidam', 'quaedam', 'quiddam', 'nihil', 'nil', 'nemo', 'nullus', 'nulla', 'nullum'],
                'confidence': 0.95
            }
        }
        
        # Irregular verb patterns (high-confidence matches)
        self.irregular_verb_patterns = {
            'sum_esse': {
                'words': ['sum', 'es', 'est', 'sumus', 'estis', 'sunt', 'eram', 'eras', 'erat', 'eramus', 'eratis', 'erant', 'ero', 'eris', 'erit', 'erimus', 'eritis', 'erunt', 'sim', 'sis', 'sit', 'simus', 'sitis', 'sint', 'essem', 'esses', 'esset', 'essemus', 'essetis', 'essent', 'esse', 'fore', 'fui', 'fuisti', 'fuit', 'fuimus', 'fuistis', 'fuerunt'],
                'confidence': 0.98
            },
            'possum_posse': {
                'words': ['possum', 'potes', 'potest', 'possumus', 'potestis', 'possunt', 'poteram', 'poteras', 'poterat', 'posse'],
                'confidence': 0.95
            },
            'volo_velle': {
                'words': ['volo', 'vis', 'vult', 'volumus', 'vultis', 'volunt', 'volebam', 'volebas', 'volebat', 'velle'],
                'confidence': 0.95
            },
            'nolo_nolle': {
                'words': ['nolo', 'non', 'vis', 'non', 'vult', 'nolumus', 'non', 'vultis', 'nolunt', 'nolle'],
                'confidence': 0.95
            },
            'malo_malle': {
                'words': ['malo', 'mavis', 'mavult', 'malumus', 'mavultis', 'malunt', 'malle'],
                'confidence': 0.95
            }
        }
        
        # Numeral patterns - NEW
        self.numeral_patterns = {
            'cardinal': {
                'words': ['unus', 'una', 'unum', 'duo', 'duae', 'tres', 'tria', 'quattuor', 'quinque', 'sex', 'septem', 'octo', 'novem', 'decem', 'viginti', 'triginta', 'centum', 'mille'],
                'confidence': 0.95
            },
            'ordinal': {
                'words': ['primus', 'prima', 'primum', 'secundus', 'secunda', 'secundum', 'tertius', 'tertia', 'tertium', 'quartus', 'quinta', 'quintum'],
                'confidence': 0.85  # Lower confidence as these can also be adjectives
			}
		}
    
    def analyze_word(self, word: str, context_hints: Optional[Dict] = None) -> MorphologicalAnalysis:
        """
        Perform comprehensive morphological analysis of a Latin word.
        
        Args:
            word: The Latin word to analyze
            context_hints: Optional context hints (surrounding words, etc.)
            
        Returns:
            MorphologicalAnalysis object with predictions and confidence scores
        """
        word_lower = word.lower().strip()
        
        # Check for exact matches first (highest confidence)
        exact_matches = self._check_exact_matches(word_lower)
        if exact_matches:
            return exact_matches
        
        # Analyze morphological patterns
        analyses = []
        
        # Check noun patterns
        noun_analysis = self._analyze_noun_patterns(word_lower)
        if noun_analysis:
            analyses.append(noun_analysis)
        
        # Check verb patterns
        verb_analysis = self._analyze_verb_patterns(word_lower)
        if verb_analysis:
            analyses.append(verb_analysis)
        
        # Check adjective patterns
        adj_analysis = self._analyze_adjective_patterns(word_lower)
        if adj_analysis:
            analyses.append(adj_analysis)
        
        # Check participle patterns
        part_analysis = self._analyze_participle_patterns(word_lower)
        if part_analysis:
            analyses.append(part_analysis)
        
        # Check adverb patterns
        adv_analysis = self._analyze_adverb_patterns(word_lower)
        if adv_analysis:
            analyses.append(adv_analysis)
        
        # Check numeral patterns
        num_analysis = self._analyze_numeral_patterns(word_lower)
        if num_analysis:
            analyses.append(num_analysis)
        
        # Apply context hints if provided
        if context_hints:
            analyses = self._apply_context_hints(analyses, context_hints)
        
        # Return the highest confidence analysis, or default
        if analyses:
            best_analysis = max(analyses, key=lambda x: x.confidence)
            return best_analysis
        else:
            # Default fallback
            return MorphologicalAnalysis(
                predicted_pos="Noun",  # Most common in Latin texts
                confidence=0.3,
                endings_found=[],
                stem_patterns=[],
                inflection_type=None,
                supporting_evidence=["Default fallback - no clear patterns detected"]
            )
    
    def _check_exact_matches(self, word: str) -> Optional[MorphologicalAnalysis]:
        """Check for exact word matches in high-confidence lists."""
        
        # Check irregular verbs first (highest confidence)
        for verb_type, patterns in self.irregular_verb_patterns.items():
            if word in patterns['words']:
                return MorphologicalAnalysis(
                    predicted_pos="Verb",
                    confidence=patterns['confidence'],
                    endings_found=[],
                    stem_patterns=[],
                    inflection_type=verb_type,
                    supporting_evidence=[f"Exact match in irregular verb list ({verb_type}): {word}"]
                )
        
        # Check pronouns
        for pronoun_type, patterns in self.pronoun_patterns.items():
            if word in patterns['words']:
                return MorphologicalAnalysis(
                    predicted_pos="Pronoun",
                    confidence=patterns['confidence'],
                    endings_found=[],
                    stem_patterns=[],
                    inflection_type=pronoun_type,
                    supporting_evidence=[f"Exact match in pronoun list ({pronoun_type}): {word}"]
                )
        
        # Check prepositions
        if word in self.preposition_patterns['common']['words']:
            return MorphologicalAnalysis(
                predicted_pos="Preposition",
                confidence=0.98,
                endings_found=[],
                stem_patterns=[],
                inflection_type=None,
                supporting_evidence=[f"Exact match in preposition list: {word}"]
            )
        
        # Check conjunctions
        if word in self.conjunction_patterns['common']['words']:
            return MorphologicalAnalysis(
                predicted_pos="Conjunction",
                confidence=0.98,
                endings_found=[],
                stem_patterns=[],
                inflection_type=None,
                supporting_evidence=[f"Exact match in conjunction list: {word}"]
            )
        
        # Check irregular adverbs
        if word in self.adverb_patterns['irregular']['words']:
            return MorphologicalAnalysis(
                predicted_pos="Adverb",
                confidence=0.95,
                endings_found=[],
                stem_patterns=[],
                inflection_type="irregular",
                supporting_evidence=[f"Exact match in irregular adverb list: {word}"]
            )
        
        return None
    
    def _analyze_noun_patterns(self, word: str) -> Optional[MorphologicalAnalysis]:
        """Analyze word for noun patterns."""
        best_confidence = 0
        best_analysis = None
        
        for decl_name, patterns in self.noun_patterns.items():
            confidence = 0
            endings_found = []
            stem_patterns = []
            evidence = []
            
            # Check for exact word matches first (highest confidence)
            if 'words' in patterns and word in patterns['words']:
                return MorphologicalAnalysis(
                    predicted_pos="Noun",
                    confidence=patterns['confidence'],
                    endings_found=[],
                    stem_patterns=[],
                    inflection_type=decl_name,
                    supporting_evidence=[f"Exact match in {decl_name} word list: {word}"]
                )
            
            # Skip morphological analysis for word lists
            if 'words' in patterns:
                continue
            
            # Check endings
            if 'endings' in patterns:
                for ending in patterns['endings']:
                    if word.endswith(ending):
                        endings_found.append(ending)
                        confidence += 0.3
                        evidence.append(f"Found {decl_name} ending: -{ending}")
            
            # Check stem patterns
            if 'stems' in patterns:
                for stem_pattern in patterns['stems']:
                    if re.search(stem_pattern, word):
                        stem_patterns.append(stem_pattern)
                        confidence += 0.2
                        evidence.append(f"Matches {decl_name} stem pattern: {stem_pattern}")
            
            # Special handling for ablative patterns
            if 'context_clues' in patterns:
                if 'long_word' in patterns['context_clues'] and len(word) > 4:
                    confidence += 0.3
                    evidence.append(f"Long word pattern supports {decl_name}")
                if 'ablative_stem' in patterns['context_clues'] and word.endswith('e'):
                    confidence += 0.2
                    evidence.append(f"Ablative stem pattern supports {decl_name}")
            
            # Apply base confidence for this declension
            if confidence > 0:
                confidence = min(confidence * patterns['confidence'], 0.95)
                
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_analysis = MorphologicalAnalysis(
                        predicted_pos="Noun",
                        confidence=confidence,
                        endings_found=endings_found,
                        stem_patterns=stem_patterns,
                        inflection_type=decl_name,
                        supporting_evidence=evidence
                    )
        
        return best_analysis
    
    def _analyze_verb_patterns(self, word: str) -> Optional[MorphologicalAnalysis]:
        """Analyze word for verb patterns."""
        best_confidence = 0
        best_analysis = None
        
        for conj_name, patterns in self.verb_patterns.items():
            confidence = 0
            endings_found = []
            stem_patterns = []
            evidence = []
            
            # Check for exact word matches first (highest confidence)
            if 'words' in patterns and word in patterns['words']:
                return MorphologicalAnalysis(
                    predicted_pos="Verb",
                    confidence=patterns['confidence'],
                    endings_found=[],
                    stem_patterns=[],
                    inflection_type=conj_name,
                    supporting_evidence=[f"Exact match in {conj_name} word list: {word}"]
                )
            
            # Skip morphological analysis for word lists
            if 'words' in patterns:
                continue
            
            # Check verb endings
            if 'endings' in patterns:
                for ending in patterns['endings']:
                    if word.endswith(ending):
                        endings_found.append(ending)
                        confidence += 0.4
                        evidence.append(f"Found {conj_name} ending: -{ending}")
            
            # Check present stem patterns
            if 'present_stems' in patterns:
                for stem_pattern in patterns['present_stems']:
                    if re.search(stem_pattern, word):
                        stem_patterns.append(stem_pattern)
                        confidence += 0.3
                        evidence.append(f"Matches {conj_name} present stem: {stem_pattern}")
            
            # Check infinitive patterns
            if 'infinitive' in patterns:
                for inf_ending in patterns['infinitive']:
                    if word.endswith(inf_ending):
                        endings_found.append(inf_ending)
                        confidence += 0.5
                        evidence.append(f"Found infinitive ending: -{inf_ending}")
            
            # Apply base confidence
            if confidence > 0:
                confidence = min(confidence * patterns['confidence'], 0.95)
                
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_analysis = MorphologicalAnalysis(
                        predicted_pos="Verb",
                        confidence=confidence,
                        endings_found=endings_found,
                        stem_patterns=stem_patterns,
                        inflection_type=conj_name,
                        supporting_evidence=evidence
                    )
        
        return best_analysis
    
    def _analyze_adjective_patterns(self, word: str) -> Optional[MorphologicalAnalysis]:
        """Analyze word for adjective patterns."""
        best_confidence = 0
        best_analysis = None
        
        for adj_type, patterns in self.adjective_patterns.items():
            confidence = 0
            endings_found = []
            stem_patterns = []
            evidence = []
            
            # Check for exact word matches first (highest confidence)
            if 'words' in patterns and word in patterns['words']:
                return MorphologicalAnalysis(
                    predicted_pos="Adjective",
                    confidence=patterns['confidence'],
                    endings_found=[],
                    stem_patterns=[],
                    inflection_type=adj_type,
                    supporting_evidence=[f"Exact match in {adj_type} word list: {word}"]
                )
            
            # Skip morphological analysis for word lists
            if 'words' in patterns:
                continue
            
            # Check adjective endings
            if 'endings' in patterns:
                for ending in patterns['endings']:
                    if word.endswith(ending):
                        endings_found.append(ending)
                        confidence += 0.3
                        evidence.append(f"Found {adj_type} adjective ending: -{ending}")
            
            # Check patterns (including high-confidence patterns)
            if 'patterns' in patterns:
                for pattern in patterns['patterns']:
                    if re.search(pattern, word):
                        stem_patterns.append(pattern)
                        confidence += 0.2
                        evidence.append(f"Matches {adj_type} pattern: {pattern}")
            
            # Check high-confidence patterns (extra boost)
            if 'high_confidence_patterns' in patterns:
                for pattern in patterns['high_confidence_patterns']:
                    if re.search(pattern, word):
                        stem_patterns.append(pattern)
                        confidence += 0.4  # Higher boost for high-confidence patterns
                        evidence.append(f"Matches high-confidence {adj_type} pattern: {pattern}")
            
            if confidence > 0:
                confidence = min(confidence * patterns['confidence'], 0.95)
                
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_analysis = MorphologicalAnalysis(
                        predicted_pos="Adjective",
                        confidence=confidence,
                        endings_found=endings_found,
                        stem_patterns=stem_patterns,
                        inflection_type=adj_type,
                        supporting_evidence=evidence
                    )
        
        return best_analysis
    
    def _analyze_participle_patterns(self, word: str) -> Optional[MorphologicalAnalysis]:
        """Analyze word for participle patterns."""
        best_confidence = 0
        best_analysis = None
        
        for part_type, patterns in self.participle_patterns.items():
            confidence = 0
            endings_found = []
            stem_patterns = []
            evidence = []
            
            # Check for exact word matches first (highest confidence)
            if 'words' in patterns and word in patterns['words']:
                return MorphologicalAnalysis(
                    predicted_pos="Participle",
                    confidence=patterns['confidence'],
                    endings_found=[],
                    stem_patterns=[],
                    inflection_type=part_type,
                    supporting_evidence=[f"Exact match in {part_type} word list: {word}"]
                )
            
            # Check high-confidence words
            if 'high_confidence_words' in patterns and word in patterns['high_confidence_words']:
                return MorphologicalAnalysis(
                    predicted_pos="Participle",
                    confidence=patterns['confidence'],
                    endings_found=[],
                    stem_patterns=[],
                    inflection_type=part_type,
                    supporting_evidence=[f"Exact match in high-confidence {part_type} word list: {word}"]
                )
            
            # Skip morphological analysis for word lists
            if 'words' in patterns or 'high_confidence_words' in patterns:
                continue
            
            # Check participle endings
            if 'endings' in patterns:
                for ending in patterns['endings']:
                    if word.endswith(ending):
                        endings_found.append(ending)
                        confidence += 0.4
                        evidence.append(f"Found {part_type} participle ending: -{ending}")
            
            # Check patterns
            if 'patterns' in patterns:
                for pattern in patterns['patterns']:
                    if re.search(pattern, word):
                        stem_patterns.append(pattern)
                        confidence += 0.3
                        evidence.append(f"Matches {part_type} pattern: {pattern}")
            
            if confidence > 0:
                confidence = min(confidence * patterns['confidence'], 0.95)
                
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_analysis = MorphologicalAnalysis(
                        predicted_pos="Participle",
                        confidence=confidence,
                        endings_found=endings_found,
                        stem_patterns=stem_patterns,
                        inflection_type=part_type,
                        supporting_evidence=evidence
                    )
        
        return best_analysis
    
    def _analyze_adverb_patterns(self, word: str) -> Optional[MorphologicalAnalysis]:
        """Analyze word for adverb patterns."""
        best_confidence = 0
        best_analysis = None
        
        for adv_type, patterns in self.adverb_patterns.items():
            confidence = 0
            endings_found = []
            stem_patterns = []
            evidence = []
            
            # Check for exact word matches first (highest confidence)
            if 'words' in patterns and word in patterns['words']:
                return MorphologicalAnalysis(
                    predicted_pos="Adverb",
                    confidence=patterns['confidence'],
                    endings_found=[],
                    stem_patterns=[],
                    inflection_type=adv_type,
                    supporting_evidence=[f"Exact match in {adv_type} word list: {word}"]
                )
            
            # Skip morphological analysis for word lists
            if 'words' in patterns:
                continue
            
            # Check exclude patterns first - skip if word matches exclusion
            if 'exclude_patterns' in patterns:
                is_excluded = any(re.search(pattern, word) for pattern in patterns['exclude_patterns'])
                if is_excluded:
                    continue
            
            # Check adverb endings
            if 'endings' in patterns:
                for ending in patterns['endings']:
                    if word.endswith(ending):
                        endings_found.append(ending)
                        confidence += 0.4
                        evidence.append(f"Found {adv_type} ending: -{ending}")
            
            # Check patterns
            if 'patterns' in patterns:
                for pattern in patterns['patterns']:
                    if re.search(pattern, word):
                        stem_patterns.append(pattern)
                        confidence += 0.2
                        evidence.append(f"Matches {adv_type} pattern: {pattern}")
            
            if confidence > 0:
                confidence = min(confidence * patterns['confidence'], 0.8)
                
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_analysis = MorphologicalAnalysis(
                        predicted_pos="Adverb",
                        confidence=confidence,
                        endings_found=endings_found,
                        stem_patterns=stem_patterns,
                        inflection_type=adv_type,
                        supporting_evidence=evidence
                    )
        
        return best_analysis
    
    def _analyze_numeral_patterns(self, word: str) -> Optional[MorphologicalAnalysis]:
        """Analyze word for numeral patterns."""
        best_confidence = 0
        best_analysis = None
        
        for num_type, patterns in self.numeral_patterns.items():
            # Check for exact word matches
            if 'words' in patterns and word in patterns['words']:
                return MorphologicalAnalysis(
                    predicted_pos="Numeral",
                    confidence=patterns['confidence'],
                    endings_found=[],
                    stem_patterns=[],
                    inflection_type=num_type,
                    supporting_evidence=[f"Exact match in {num_type} numeral list: {word}"]
                )
        
        return best_analysis
    
    def _apply_context_hints(self, analyses: List[MorphologicalAnalysis], hints: Dict) -> List[MorphologicalAnalysis]:
        """Apply context hints to boost or reduce confidence of analyses."""
        return analyses
    
    def get_pos_likelihood_score(self, word: str, pos: str) -> float:
        """Get a likelihood score (0.0-1.0) for a word being a specific POS."""
        analysis = self.analyze_word(word)
        
        if analysis.predicted_pos == pos:
            return analysis.confidence
        else:
            return max(0.1, 1.0 - analysis.confidence)
    
    def get_morphological_hints(self, word: str) -> Dict[str, float]:
        """Get morphological hints as POS -> confidence mapping."""
        analysis = self.analyze_word(word)
        
        hints = {
            "Noun": 0.2,
            "Verb": 0.2,
            "Adjective": 0.2,
            "Participle": 0.1,
            "Adverb": 0.1,
            "Preposition": 0.05,
            "Conjunction": 0.05,
            "Pronoun": 0.1
        }
        
        # Boost the predicted POS
        hints[analysis.predicted_pos] = analysis.confidence
        
        # Normalize so they sum to 1.0
        total = sum(hints.values())
        if total > 0:
            hints = {k: v/total for k, v in hints.items()}
        
        return hints
