# Lue - Voices and Languages Guide

This document explains the speakers and languages included in the Edge, Kokoro, OpenAI, NanoGPT, Speechify, gTTS, and CapCut TTS models. Edge and Kokoro are part of Lue’s default installation; OpenAI, NanoGPT, and Speechify require an API key; gTTS is free (no key) but relies on an unofficial/rate-limited service; CapCut TTS is an optional, unofficial integration that also needs no key.

***

## Configuration

To configure voices and languages, edit the `lue/config.py` file:

```python
# Voice settings
TTS_VOICES = {
    "edge": "en-US-JennyNeural",  # Default Edge voice
    "kokoro": "af_heart",         # Default Kokoro voice
    "openai": "alloy",            # Default OpenAI voice
    "nanogpt": "Rex",             # Default NanoGPT voice
    "speechify": "wren",          # Default Speechify voice
    "gtts": "en",                 # Default gTTS language code (or set LUE_GTTS_LANG)
    "capcut": "BV074_streaming",  # Default CapCut streaming voice
    "googlecloud": "en-US-Chirp3-HD-Aoede",  # Default Google Cloud (Chirp 3: HD) voice
}

# Language settings for TTS models
TTS_LANGUAGE_CODES = {
    "kokoro": "a",  # Language code for Kokoro TTS
    "gtts": "en",   # Fallback for TTS_VOICES["gtts"]
}
```

***

## Supported Languages and Codes

### Edge Model Language Codes

You don't need to specify language code for the Edge TTS model. Edge indicates the language in standard locale codes (e.g., `en-US`, `fr-FR`, `ja-JP`) within the speaker name. See the full list of Edge voices below.

### Kokoro Model Language Codes

When using Kokoro, make sure the `lang_code` matches your selected voice. For more detailed information, refer to Kokoro TTS documentation: https://github.com/hexgrad/kokoro.

| Language | Code | Notes |
| :--- | :--- | :--- |
| **American English** | `a` | Default language |
| **British English** | `b` | |
| **Spanish** | `e` | espeak-ng `es` fallback |
| **French** | `f` | espeak-ng `fr-fr` fallback |
| **Hindi** | `h` | espeak-ng `hi` fallback |
| **Italian** | `i` | espeak-ng `it` fallback |
| **Brazilian Portuguese**| `p` | espeak-ng `pt-br` fallback |
| **Japanese** | `j` | Requires `pip install misaki[ja]` |
| **Mandarin Chinese** | `z` | Requires `pip install misaki[zh]` |

***

## Available Voices by Language

### Edge Voices

Edge TTS provides a wide variety of voices across many languages. Always include the full language code, country code, and voice name exactly as shown (e.g., en-US-JennyNeural):

> **Tip:** press `V` in the reader to browse this list live and pick a voice without restarting. The lists below are a static copy you can use with `--voice`, `TTS_VOICES`, or an alias.

#### Afrikaans (South Africa)

*   af-ZA-AdriNeural (Female)
*   af-ZA-WillemNeural (Male)

#### Albanian (Albania)

*   sq-AL-AnilaNeural (Female)
*   sq-AL-IlirNeural (Male)

#### Amharic (Ethiopia)

*   am-ET-AmehaNeural (Male)
*   am-ET-MekdesNeural (Female)

#### Arabic

*   ar-DZ-AminaNeural (Female) - Algeria
*   ar-DZ-IsmaelNeural (Male) - Algeria
*   ar-BH-AliNeural (Male) - Bahrain
*   ar-BH-LailaNeural (Female) - Bahrain
*   ar-EG-SalmaNeural (Female) - Egypt
*   ar-EG-ShakirNeural (Male) - Egypt
*   ar-IQ-BasselNeural (Male) - Iraq
*   ar-IQ-RanaNeural (Female) - Iraq
*   ar-JO-SanaNeural (Female) - Jordan
*   ar-JO-TaimNeural (Male) - Jordan
*   ar-KW-FahedNeural (Male) - Kuwait
*   ar-KW-NouraNeural (Female) - Kuwait
*   ar-LB-LaylaNeural (Female) - Lebanon
*   ar-LB-RamiNeural (Male) - Lebanon
*   ar-LY-ImanNeural (Female) - Libya
*   ar-LY-OmarNeural (Male) - Libya
*   ar-MA-JamalNeural (Male) - Morocco
*   ar-MA-MounaNeural (Female) - Morocco
*   ar-OM-AbdullahNeural (Male) - Oman
*   ar-OM-AyshaNeural (Female) - Oman
*   ar-QA-AmalNeural (Female) - Qatar
*   ar-QA-MoazNeural (Male) - Qatar
*   ar-SA-HamedNeural (Male) - Saudi Arabia
*   ar-SA-ZariyahNeural (Female) - Saudi Arabia
*   ar-SY-AmanyNeural (Female) - Syria
*   ar-SY-LaithNeural (Male) - Syria
*   ar-TN-HediNeural (Male) - Tunisia
*   ar-TN-ReemNeural (Female) - Tunisia
*   ar-AE-FatimaNeural (Female) - United Arab Emirates
*   ar-AE-HamdanNeural (Male) - United Arab Emirates
*   ar-YE-MaryamNeural (Female) - Yemen
*   ar-YE-SalehNeural (Male) - Yemen

#### Azerbaijani (Azerbaijan)

*   az-AZ-BabekNeural (Male)
*   az-AZ-BanuNeural (Female)

#### Bengali

*   bn-BD-NabanitaNeural (Female) - Bangladesh
*   bn-BD-PradeepNeural (Male) - Bangladesh
*   bn-IN-BashkarNeural (Male) - India
*   bn-IN-TanishaaNeural (Female) - India

#### Bosnian (Bosnia and Herzegovina)

*   bs-BA-GoranNeural (Male)
*   bs-BA-VesnaNeural (Female)

#### Bulgarian (Bulgaria)

*   bg-BG-BorislavNeural (Male)
*   bg-BG-KalinaNeural (Female)

#### Burmese (Myanmar)

*   my-MM-NilarNeural (Female)
*   my-MM-ThihaNeural (Male)

#### Catalan (Spain)

*   ca-ES-EnricNeural (Male)
*   ca-ES-JoanaNeural (Female)

#### Chinese

*   zh-HK-HiuGaaiNeural (Female) - Hong Kong
*   zh-HK-HiuMaanNeural (Female) - Hong Kong
*   zh-HK-WanLungNeural (Male) - Hong Kong
*   zh-CN-XiaoxiaoNeural (Female) - Mandarin
*   zh-CN-XiaoyiNeural (Female) - Mandarin
*   zh-CN-YunjianNeural (Male) - Mandarin
*   zh-CN-YunxiNeural (Male) - Mandarin
*   zh-CN-YunxiaNeural (Male) - Mandarin
*   zh-CN-YunyangNeural (Male) - Mandarin
*   zh-CN-liaoning-XiaobeiNeural (Female) - Liaoning
*   zh-TW-HsiaoChenNeural (Female) - Taiwanese Mandarin
*   zh-TW-YunJheNeural (Male) - Taiwanese Mandarin
*   zh-TW-HsiaoYuNeural (Female) - Taiwanese Mandarin
*   zh-CN-shaanxi-XiaoniNeural (Female) - Shaanxi

#### Croatian (Croatia)

*   hr-HR-GabrijelaNeural (Female)
*   hr-HR-SreckoNeural (Male)

#### Czech (Czech Republic)

*   cs-CZ-AntoninNeural (Male)
*   cs-CZ-VlastaNeural (Female)

#### Danish (Denmark)

*   da-DK-ChristelNeural (Female)
*   da-DK-JeppeNeural (Male)

#### Dutch

*   nl-BE-ArnaudNeural (Male) - Belgium
*   nl-BE-DenaNeural (Female) - Belgium
*   nl-NL-ColetteNeural (Female) - Netherlands
*   nl-NL-FennaNeural (Female) - Netherlands
*   nl-NL-MaartenNeural (Male) - Netherlands

#### English

*   en-AU-NatashaNeural (Female) - Australia
*   en-AU-WilliamNeural (Male) - Australia
*   en-CA-ClaraNeural (Female) - Canada
*   en-CA-LiamNeural (Male) - Canada
*   en-HK-SamNeural (Male) - Hong Kong
*   en-HK-YanNeural (Female) - Hong Kong
*   en-IN-NeerjaNeural (Female) - India
*   en-IN-PrabhatNeural (Male) - India
*   en-IE-ConnorNeural (Male) - Ireland
*   en-IE-EmilyNeural (Female) - Ireland
*   en-KE-AsiliaNeural (Female) - Kenya
*   en-KE-ChilembaNeural (Male) - Kenya
*   en-NZ-MitchellNeural (Male) - New Zealand
*   en-NZ-MollyNeural (Female) - New Zealand
*   en-NG-AbeoNeural (Male) - Nigeria
*   en-NG-EzinneNeural (Female) - Nigeria
*   en-PH-JamesNeural (Male) - Philippines
*   en-PH-RosaNeural (Female) - Philippines
*   en-SG-LunaNeural (Female) - Singapore
*   en-SG-WayneNeural (Male) - Singapore
*   en-ZA-LeahNeural (Female) - South Africa
*   en-ZA-LukeNeural (Male) - South Africa
*   en-TZ-ElimuNeural (Male) - Tanzania
*   en-TZ-ImaniNeural (Female) - Tanzania
*   en-GB-LibbyNeural (Female) - United Kingdom
*   en-GB-MaisieNeural (Female) - United Kingdom
*   en-GB-RyanNeural (Male) - United Kingdom
*   en-GB-SoniaNeural (Female) - United Kingdom
*   en-GB-ThomasNeural (Male) - United Kingdom
*   en-US-AriaNeural (Female) - United States
*   en-US-AnaNeural (Female) - United States
*   en-US-ChristopherNeural (Male) - United States
*   en-US-EricNeural (Male) - United States
*   en-US-GuyNeural (Male) - United States
*   **en-US-JennyNeural** (Female) - Default US English voice
*   en-US-MichelleNeural (Female) - United States
*   en-US-RogerNeural (Male) - United States
*   en-US-SteffanNeural (Male) - United States

#### Estonian (Estonia)

*   et-EE-AnuNeural (Female)
*   et-EE-KertNeural (Male)

#### Filipino (Philippines)

*   fil-PH-AngeloNeural (Male)
*   fil-PH-BlessicaNeural (Female)

#### Finnish (Finland)

*   fi-FI-HarriNeural (Male)
*   fi-FI-NooraNeural (Female)

#### French

*   fr-BE-CharlineNeural (Female) - Belgium
*   fr-BE-GerardNeural (Male) - Belgium
*   fr-CA-AntoineNeural (Male) - Canada
*   fr-CA-JeanNeural (Male) - Canada
*   fr-CA-SylvieNeural (Female) - Canada
*   fr-FR-DeniseNeural (Female) - France
*   fr-FR-EloiseNeural (Female) - France
*   fr-FR-HenriNeural (Male) - France
*   fr-CH-ArianeNeural (Female) - Switzerland
*   fr-CH-FabriceNeural (Male) - Switzerland

#### Galician (Spain)

*   gl-ES-RoiNeural (Male)
*   gl-ES-SabelaNeural (Female)

#### Georgian (Georgia)

*   ka-GE-EkaNeural (Female)
*   ka-GE-GiorgiNeural (Male)

#### German

*   de-AT-IngridNeural (Female) - Austria
*   de-AT-JonasNeural (Male) - Austria
*   de-DE-AmalaNeural (Female) - Germany
*   de-DE-ConradNeural (Male) - Germany
*   de-DE-KatjaNeural (Female) - Germany
*   de-DE-KillianNeural (Male) - Germany
*   de-CH-JanNeural (Male) - Switzerland
*   de-CH-LeniNeural (Female) - Switzerland

#### Greek (Greece)

*   el-GR-AthinaNeural (Female)
*   el-GR-NestorasNeural (Male)

#### Gujarati (India)

*   gu-IN-DhwaniNeural (Female)
*   gu-IN-NiranjanNeural (Male)

#### Hebrew (Israel)

*   he-IL-AvriNeural (Male)
*   he-IL-HilaNeural (Female)

#### Hindi (India)

*   hi-IN-MadhurNeural (Male)
*   hi-IN-SwaraNeural (Female)

#### Hungarian (Hungary)

*   hu-HU-NoemiNeural (Female)
*   hu-HU-TamasNeural (Male)

#### Icelandic (Iceland)

*   is-IS-GudrunNeural (Female)
*   is-IS-GunnarNeural (Male)

#### Indonesian (Indonesia)

*   id-ID-ArdiNeural (Male)
*   id-ID-GadisNeural (Female)

#### Irish (Ireland)

*   ga-IE-ColmNeural (Male)
*   ga-IE-OrlaNeural (Female)

#### Italian (Italy)

*   it-IT-DiegoNeural (Male)
*   it-IT-ElsaNeural (Female)
*   it-IT-IsabellaNeural (Female)

#### Japanese (Japan)

*   ja-JP-KeitaNeural (Male)
*   ja-JP-NanamiNeural (Female)

#### Javanese (Indonesia)

*   jv-ID-DimasNeural (Male)
*   jv-ID-SitiNeural (Female)

#### Kannada (India)

*   kn-IN-GaganNeural (Male)
*   kn-IN-SapnaNeural (Female)

#### Kazakh (Kazakhstan)

*   kk-KZ-AigulNeural (Female)
*   kk-KZ-DauletNeural (Male)

#### Khmer (Cambodia)

*   km-KH-PisethNeural (Male)
*   km-KH-SreymomNeural (Female)

#### Korean (Korea)

*   ko-KR-InJoonNeural (Male)
*   ko-KR-SunHiNeural (Female)

#### Lao (Laos)

*   lo-LA-ChanthavongNeural (Male)
*   lo-LA-KeomanyNeural (Female)

#### Latvian (Latvia)

*   lv-LV-EveritaNeural (Female)
*   lv-LV-NilsNeural (Male)

#### Lithuanian (Lithuania)

*   lt-LT-LeonasNeural (Male)
*   lt-LT-OnaNeural (Female)

#### Macedonian (North Macedonia)

*   mk-MK-AleksandarNeural (Male)
*   mk-MK-MarijaNeural (Female)

#### Malay (Malaysia)

*   ms-MY-OsmanNeural (Male)
*   ms-MY-YasminNeural (Female)

#### Malayalam (India)

*   ml-IN-MidhunNeural (Male)
*   ml-IN-SobhanaNeural (Female)

#### Maltese (Malta)

*   mt-MT-GraceNeural (Female)
*   mt-MT-JosephNeural (Male)

#### Marathi (India)

*   mr-IN-AarohiNeural (Female)
*   mr-IN-ManoharNeural (Male)

#### Mongolian (Mongolia)

*   mn-MN-BataaNeural (Male)
*   mn-MN-YesuiNeural (Female)

#### Nepali (Nepal)

*   ne-NP-HemkalaNeural (Female)
*   ne-NP-SagarNeural (Male)

#### Norwegian (Bokmål, Norway)

*   nb-NO-FinnNeural (Male)
*   nb-NO-PernilleNeural (Female)

#### Pashto (Afghanistan)

*   ps-AF-GulNawazNeural (Male)
*   ps-AF-LatifaNeural (Female)

#### Persian (Iran)

*   fa-IR-DilaraNeural (Female)
*   fa-IR-FaridNeural (Male)

#### Polish (Poland)

*   pl-PL-MarekNeural (Male)
*   pl-PL-ZofiaNeural (Female)

#### Portuguese

*   pt-BR-AntonioNeural (Male) - Brazil
*   pt-BR-FranciscaNeural (Female) - Brazil
*   pt-PT-DuarteNeural (Male) - Portugal
*   pt-PT-RaquelNeural (Female) - Portugal

#### Romanian (Romania)

*   ro-RO-AlinaNeural (Female)
*   ro-RO-EmilNeural (Male)

#### Russian (Russia)

*   ru-RU-DmitryNeural (Male)
*   ru-RU-SvetlanaNeural (Female)

#### Serbian (Serbia)

*   sr-RS-NicholasNeural (Male)
*   sr-RS-SophieNeural (Female)

#### Sinhala (Sri Lanka)

*   si-LK-SameeraNeural (Male)
*   si-LK-ThiliniNeural (Female)

#### Slovak (Slovakia)

*   sk-SK-LukasNeural (Male)
*   sk-SK-ViktoriaNeural (Female)

#### Slovenian (Slovenia)

*   sl-SI-PetraNeural (Female)
*   sl-SI-RokNeural (Male)

#### Somali (Somalia)

*   so-SO-MuuseNeural (Male)
*   so-SO-UbaxNeural (Female)

#### Spanish

*   es-AR-ElenaNeural (Female) - Argentina
*   es-AR-TomasNeural (Male) - Argentina
*   es-BO-MarceloNeural (Male) - Bolivia
*   es-BO-SofiaNeural (Female) - Bolivia
*   es-CL-CatalinaNeural (Female) - Chile
*   es-CL-LorenzoNeural (Male) - Chile
*   es-CO-GonzaloNeural (Male) - Colombia
*   es-CO-SalomeNeural (Female) - Colombia
*   es-CR-JuanNeural (Male) - Costa Rica
*   es-CR-MariaNeural (Female) - Costa Rica
*   es-CU-BelkysNeural (Female) - Cuba
*   es-CU-ManuelNeural (Male) - Cuba
*   es-DO-EmilioNeural (Male) - Dominican Republic
*   es-DO-RamonaNeural (Female) - Dominican Republic
*   es-EC-AndreaNeural (Female) - Ecuador
*   es-EC-LuisNeural (Male) - Ecuador
*   es-SV-LorenaNeural (Female) - El Salvador
*   es-SV-RodrigoNeural (Male) - El Salvador
*   es-GQ-JavierNeural (Male) - Equatorial Guinea
*   es-GQ-TeresaNeural (Female) - Equatorial Guinea
*   es-GT-AndresNeural (Male) - Guatemala
*   es-GT-MartaNeural (Female) - Guatemala
*   es-HN-CarlosNeural (Male) - Honduras
*   es-HN-KarlaNeural (Female) - Honduras
*   es-MX-DaliaNeural (Female) - Mexico
*   es-MX-JorgeNeural (Male) - Mexico
*   es-NI-FedericoNeural (Male) - Nicaragua
*   es-NI-YolandaNeural (Female) - Nicaragua
*   es-PA-MargaritaNeural (Female) - Panama
*   es-PA-RobertoNeural (Male) - Panama
*   es-PY-MarioNeural (Male) - Paraguay
*   es-PY-TaniaNeural (Female) - Paraguay
*   es-PE-AlexNeural (Male) - Peru
*   es-PE-CamilaNeural (Female) - Peru
*   es-PR-KarinaNeural (Female) - Puerto Rico
*   es-PR-VictorNeural (Male) - Puerto Rico
*   es-ES-AlvaroNeural (Male) - Spain
*   es-ES-ElviraNeural (Female) - Spain
*   es-US-AlonsoNeural (Male) - United States
*   es-US-PalomaNeural (Female) - United States
*   es-UY-MateoNeural (Male) - Uruguay
*   es-UY-ValentinaNeural (Female) - Uruguay
*   es-VE-PaolaNeural (Female) - Venezuela
*   es-VE-SebastianNeural (Male) - Venezuela

#### Sundanese (Indonesia)

*   su-ID-JajangNeural (Male)
*   su-ID-TutiNeural (Female)

#### Swahili

*   sw-KE-RafikiNeural (Male) - Kenya
*   sw-KE-ZuriNeural (Female) - Kenya
*   sw-TZ-DaudiNeural (Male) - Tanzania
*   sw-TZ-RehemaNeural (Female) - Tanzania

#### Swedish (Sweden)

*   sv-SE-MattiasNeural (Male)
*   sv-SE-SofieNeural (Female)

#### Tamil

*   ta-IN-PallaviNeural (Female) - India
*   ta-IN-ValluvarNeural (Male) - India
*   ta-MY-KaniNeural (Female) - Malaysia
*   ta-MY-SuryaNeural (Male) - Malaysia
*   ta-SG-AnbuNeural (Male) - Singapore
*   ta-SG-VenbaNeural (Female) - Singapore
*   ta-LK-KumarNeural (Male) - Sri Lanka
*   ta-LK-SaranyaNeural (Female) - Sri Lanka

#### Telugu (India)

*   te-IN-MohanNeural (Male)
*   te-IN-ShrutiNeural (Female)

#### Thai (Thailand)

*   th-TH-NiwatNeural (Male)
*   th-TH-PremwadeeNeural (Female)

#### Turkish (Turkey)

*   tr-TR-AhmetNeural (Male)
*   tr-TR-EmelNeural (Female)

#### Ukrainian (Ukraine)

*   uk-UA-OstapNeural (Male)
*   uk-UA-PolinaNeural (Female)

#### Urdu

*   ur-IN-GulNeural (Female) - India
*   ur-IN-SalmanNeural (Male) - India
*   ur-PK-AsadNeural (Male) - Pakistan
*   ur-PK-UzmaNeural (Female) - Pakistan

#### Uzbek (Uzbekistan)

*   uz-UZ-MadinaNeural (Female)
*   uz-UZ-SardorNeural (Male)

#### Vietnamese (Vietnam)

*   vi-VN-HoaiMyNeural (Female)
*   vi-VN-NamMinhNeural (Male)

#### Welsh (United Kingdom)

*   cy-GB-AledNeural (Male)
*   cy-GB-NiaNeural (Female)

#### Zulu (South Africa)

*   zu-ZA-ThandoNeural (Female)
*   zu-ZA-ThembaNeural (Male)

***

### Kokoro Voices

#### American English (`lang_code='a'`)

*   **af_heart** (Female)
*   af_alloy (Female)
*   af_aoede (Female)
*   af_bella (Female)
*   af_jessica (Female)
*   af_kore (Female)
*   af_nicole (Female)
*   af_nova (Female)
*   af_river (Female)
*   af_sarah (Female)
*   af_sky (Female)
*   am_adam (Male)
*   am_echo (Male)
*   am_eric (Male)
*   am_fenrir (Male)
*   am_liam (Male)
*   am_michael (Male)
*   am_onyx (Male)
*   am_puck (Male)
*   am_santa (Male)

#### British English (`lang_code='b'`)

*   bf_alice (Female)
*   bf_emma (Female)
*   bf_isabella (Female)
*   bf_lily (Female)
*   bm_daniel (Male)
*   bm_fable (Male)
*   bm_george (Male)
*   bm_lewis (Male)

#### Japanese (`lang_code='j'`)

*   jf_alpha (Female)
*   jf_gongitsune (Female)
*   jf_nezumi (Female)
*   jf_tebukuro (Female)
*   jm_kumo (Male)

#### Mandarin Chinese (`lang_code='z'`)

*   zf_xiaobei (Female)
*   zf_xiaoni (Female)
*   zf_xiaoxiao (Female)
*   zf_xiaoyi (Female)
*   zm_yunjian (Male)
*   zm_yunxi (Male)
*   zm_yunxia (Male)
*   zm_yunyang (Male)

#### Spanish (`lang_code='e'`)

*   ef_dora (Female)
*   em_alex (Male)
*   em_santa (Male)

#### French (`lang_code='f'`)

*   ff_siwis (Female)

#### Hindi (`lang_code='h'`)

*   hf_alpha (Female)
*   hf_beta (Female)
*   hm_omega (Male)
*   hm_psi (Male)

#### Italian (`lang_code='i'`)

*   if_sara (Female)
*   im_nicola (Male)

#### Brazilian Portuguese (`lang_code='p'`)

*   pf_dora (Female)
*   pm_alex (Male)
*   pm_santa (Male)

***

### OpenAI TTS

OpenAI TTS uses cloud-based voices powered by OpenAI's Speech API. It requires an API key and an internet connection. Unlike Edge and Kokoro, OpenAI TTS does not provide word-level timing metadata, so the reader automatically falls back to sentence-level highlighting.

#### Setup

1. Set your API key: `export OPENAI_API_KEY='your-key'`
2. Install the package: `pip install 'lue-reader[openai]'`
3. Use with: `lue book.epub --tts openai`

#### Available Voices

| Voice | Gender | Notes |
| :--- | :--- | :--- |
| **alloy** | Neutral | Default voice, balanced tone |
| echo | Male | Clear and articulate |
| fable | Male | Expressive, storytelling style |
| onyx | Male | Deep and authoritative |
| nova | Female | Warm and friendly |
| shimmer | Female | Soft and gentle |

#### Models

| Model | Quality | Cost (per 1M chars) | Notes |
| :--- | :--- | :--- | :--- |
| tts-1 | Standard | $15 | Fast, default model |
| tts-1-hd | High definition | $30 | Higher quality, slightly slower |
| gpt-4o-mini-tts | Enhanced | Varies | Uses GPT-4o-mini for more natural speech |

The current implementation uses `tts-1` by default for best speed-to-cost ratio.

#### Pricing

- **tts-1**: $15.00 per 1 million characters
- **tts-1-hd**: $30.00 per 1 million characters
- **gpt-4o-mini-tts**: Pricing varies

For reference, a typical eBook chapter (5,000 words ≈ 30,000 characters) costs approximately $0.45 with tts-1.

#### Limitations

- **No native word timing**: OpenAI TTS does not provide word-level timing metadata. The reader uses its estimated word schedule by default (approximate). Set `LUE_ESTIMATED_WORD_HIGHLIGHT=0` for sentence-level highlighting.
- **Internet required**: Audio generation requires an active internet connection.
- **Rate limits**: OpenAI API has rate limits. Very large books may need to be read in sessions.
- **4096 character limit**: Each request is limited to 4096 characters. Lue automatically splits text by sentence, so this is handled transparently.

***

### CapCut TTS

`CapCut TTS` wraps the **[K07VN/capcut-tts-api](https://github.com/K07VN/capcut-tts-api)** SDK, which drives CapCut's online text-to-speech service. It needs **no API key**, only an internet connection and a CapCut account's free credit allowance.

> **⚠️ Unofficial, use at your own risk.** This integration reverse-engineers CapCut's private web API. It spoofs a desktop device/signature to authenticate, which likely violates CapCut's Terms of Service and may lead to account restrictions. It may break at any time if CapCut changes its API. You are responsible for how you use it, including any credits consumed and compliance with CapCut's terms. Do not hammer the service — respect its rate limits.

#### Setup

1. Install the extra (the SDK is a git dependency, not on PyPI, and the extra
   only resolves from a source checkout — see the note below):
   `pip install '.[capcut]'`
2. Use it: `lue book.epub --tts capcut`

> **PyPI note.** The `capcut` extra contains a PEP 508 direct URL
> (`capcut-tts-api @ git+…`). PyPI rejects published metadata with direct URL
> requirements, so this extra exists only in the source tree and is **not
> available from a PyPI install**. From a source checkout, either use the extra
> as shown above, or install the pinned SDK and then Lue itself (both steps are
> required — the SDK alone does not install Lue):
>
> ```bash
> pip install "capcut-tts-api @ git+https://github.com/K07VN/capcut-tts-api@7ab87fbd12cbafa60bea4a48903eddf42a939b07"
> pip install .            # or: pip install -e .
> ```

The provider produces MP3 audio and does **not** expose word-level timing, so Lue uses its estimated word schedule (approximate) by default; set `LUE_ESTIMATED_WORD_HIGHLIGHT=0` for sentence-level highlighting.

#### Voices

CapCut voices are numeric resource IDs exposed by the SDK's catalogue (`data/Voice.json`). Set a voice with `--voice <id>` or change `TTS_VOICES["capcut"]` in `lue/config.py`. When the catalogue is unavailable, Lue falls back to the SDK's built-in streaming voice:

| Voice | Notes |
| :--- | :--- |
| **BV074_streaming** | Default. Built-in streaming voice; works even when `Voice.json` cannot be loaded. |
| *other IDs* | Populated by the SDK's `list_voices()`; exact values depend on the installed SDK revision. |

#### Environment variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LUE_CAPCUT_TTS_TIMEOUT` | `120` | Per-request wall-clock timeout in seconds (30s floor). Covers submit + poll + download. |
| `LUE_CAPCUT_TTS_MAX_RETRIES` | `2` | Retry attempts for transient failures (0-10). |
| `LUE_CAPCUT_TTS_RETRY_BASE_DELAY` | `2.0` | Base delay in seconds for exponential backoff (0.5s floor). |
| `LUE_CAPCUT_TTS_RATE` | `1.0` | Speaking rate, clamped to the accepted range **0.5-2.0**. **Ignored by the pinned SDK (v1.5.0)**, which has no `rate` parameter; Lue warns at startup when a non-default value is set. Takes effect once the SDK adds rate support. |
| `LUE_CAPCUT_RESOURCE_ID` | *unset* | Optional resource/voice-catalogue override forwarded to `create_tts_task`. |
| `LUE_CAPCUT_TTS_WARMUP` | `false` | Set to `true`/`1` to synthesize a throwaway sentence on startup. |

> **Speaking rate is currently a no-op.** The pinned `capcut-tts-api` revision
> (v1.5.0) does not expose a `rate` argument on `create_tts_task`. Lue accepts
> `LUE_CAPCUT_TTS_RATE` and clamps it, but the value is dropped by the SDK; a
> warning is printed at startup when it differs from the default. The setting
> will take effect as soon as the SDK supports rate control.

#### Limitations

- **No native word timing**: word highlighting uses the estimated schedule (approximate) by default; `LUE_ESTIMATED_WORD_HIGHLIGHT=0` opts out to sentence level.
- **Unofficial API**: reverse-engineered and subject to change without notice; not affiliated with CapCut/ByteDance.
- **Device spoofing & ToS**: the SDK impersonates the CapCut desktop client; use may breach CapCut's terms and consume account credits.
- **Rate limits / credits**: CapCut may throttle requests or exhaust free credits; avoid large batches in quick succession.
- **Git-only dependency**: installs from GitHub, so it requires network access at install time. The `capcut` extra pins an immutable commit SHA for reproducibility; if you install manually, replicate the pin and then install Lue itself: `pip install 'git+https://github.com/K07VN/capcut-tts-api@7ab87fbd12cbafa60bea4a48903eddf42a939b07' && pip install .`. PyPI has no `capcut-tts-api` release, so only installers that understand PEP 508 `git+` URLs (pip, uv) can resolve this extra; the extra is never uploaded to PyPI.

***

### gTTS (Google Translate TTS)

`gTTS` wraps Google Translate's free text-to-speech endpoint. It needs **no API key**, only an internet connection.

#### Setup

1. Install the extra: `pip install 'lue-reader[free]'`
2. Use with: `lue book.epub --tts gtts`

#### Languages

gTTS is selected by a language code rather than a named voice. The value is resolved in this order — the first non-empty one wins:

1. `--lang` (or `--voice`, which gTTS also treats as a language code)
2. `LUE_GTTS_LANG` environment variable
3. `TTS_VOICES["gtts"]` in `lue/config.py` (default: `en`) — the usual knob to change
4. `TTS_LANGUAGE_CODES["gtts"]` in `lue/config.py` (fallback alias, default: `en`)

Common codes: `en`, `fr`, `de`, `es`, `it`, `ja`, `zh-CN`. Deprecated regional tags such as `en-uk` are still accepted and fall back to `en`; for a British accent prefer `en` together with `LUE_GTTS_TLD=co.uk`.

```bash
# Per-run override
lue book.epub --tts gtts --lang fr

# New default for every run
LUE_GTTS_LANG=de lue book.epub --tts gtts
```

Or edit the config default:

```python
# lue/config.py
TTS_VOICES = {
    ...
    "gtts": "ja",  # Default gTTS language code
}
```

An unsupported or malformed code is reported during startup and disables TTS for the session, rather than failing on every sentence.

Optional environment variables:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LUE_GTTS_TLD` | `com` | Top-level domain of the Google Translate endpoint (e.g. `us`, `co.uk`, `co.in`). Validated at startup: a value that does not look like `com`/`co.uk`/`de` disables gTTS for the session instead of failing on every sentence. |
| `LUE_GTTS_SLOW` | `false` | Set to `true`/`1` for slower speech. |
| `LUE_GTTS_LANG` | `en` | Default language code; overrides `TTS_VOICES["gtts"]`. |
| `LUE_GTTS_TIMEOUT` | `30` | Timeout in seconds for each 100-character chunk request (floored at `5`). The overall budget for a sentence is `chunks × this value + 10s`, so long sentences are not aborted while later chunks are still in flight. A sentence that exceeds its budget is retried by the audio pipeline. |

#### Limitations

- **No native word timing**: word highlighting uses the estimated schedule (approximate) by default; `LUE_ESTIMATED_WORD_HIGHLIGHT=0` opts out to sentence level.
- **Rate limits**: Google may throttle or temporarily block frequent requests. Avoid very large batches in quick succession.
- **Unofficial endpoint**: relies on Google Translate's public TTS, which may change without notice.

***

### NanoGPT TTS (SpaceXAI `xai-tts`)

NanoGPT TTS uses the NanoGPT gateway (`https://nano-gpt.com/api/tts`) to reach the Runware-hosted SpaceXAI text-to-speech model. It requires a NanoGPT API key and an internet connection. The provider does not expose word-level timing metadata, so the reader shows word highlighting from its estimated schedule (approximate; see the README section "Word Highlighting Without Native Timings").

#### Setup

1. Set your API key: `export NANOGPT_API_KEY='your-key'`
2. Install the dependency: `pip install lue[nanogpt]` (or `pip install httpx`)
3. Use with: `lue book.epub --tts nanogpt`

#### Available Voices

| Voice | Notes |
| :--- | :--- |
| **Rex** | Default voice |
| Eve | Alternative voice |
| Ara | Alternative voice |
| Leo | Alternative voice |
| Sal | Alternative voice |

Select a voice with `--voice`, e.g. `lue book.epub --tts nanogpt --voice Eve`.

#### Models

| Model | Notes |
| :--- | :--- |
| xai-tts | SpaceXAI TTS (default). Multilingual auto-detection, inline expressive controls. Set `NANOGPT_TTS_MODEL` to override. |

#### Configuration

| Environment variable | Default | Description |
| :--- | :--- | :--- |
| `NANOGPT_API_KEY` | *(required)* | NanoGPT API key |
| `NANOGPT_TTS_MODEL` | `xai-tts` | TTS model ID |
| `NANOGPT_BASE_URL` | `https://nano-gpt.com/api` | API base URL |
| `LUE_NANOGPT_TTS_SPEED` | `1` | Synthesis speed (clamped to 0.7–1.5) |
| `LUE_NANOGPT_TTS_TIMEOUT` | `30` | Per-request timeout (seconds) |
| `LUE_NANOGPT_TTS_MAX_RETRIES` | `3` | Max retries for transient failures |

#### Pricing

- **xai-tts**: $0.0165 per 1000 characters ($16.50 per 1 million characters)

For reference, a typical eBook chapter (5,000 words ≈ 30,000 characters) costs approximately $0.495.

#### Limitations

- **No native word timing**: word highlighting uses the estimated schedule (approximate) by default; `LUE_ESTIMATED_WORD_HIGHLIGHT=0` opts out to sentence level.
- **Internet required**: Audio generation requires an active internet connection.
- **5000 character limit**: Each request is limited to 5000 characters. Lue automatically chunks longer text at sentence boundaries and concatenates the audio, so this is handled transparently.
- **Usage costs**: Every uncached sentence is a billed API call. The TTS cache avoids re-generating already-heard sentences.

***

### Speechify TTS (Simba `simba-3.2`)

Speechify TTS talks to the Speechify Build API (`https://api.speechify.ai/v1/audio/speech`) to synthesize speech with the Simba model family. It requires a Speechify API key and an internet connection. Unlike the other cloud providers, Speechify returns **word-level speech marks with every response**, so the reader keeps word-level highlighting.

#### Setup

1. Set your API key: `export SPEECHIFY_API_KEY='your-key'`
2. Install the dependency: `pip install lue[speechify]` (or `pip install httpx`)
3. Use with: `lue book.epub --tts speechify`

#### Available Voices

| Voice | Notes |
| :--- | :--- |
| **wren** | Default voice |
| george | Alternative voice |
| henry | Alternative voice |
| carly | Alternative voice |
| sabrina | Alternative voice |

Select a voice with `--voice`, e.g. `lue book.epub --tts speechify --voice george`. Call `GET /v1/voices` with your key to list every voice your workspace can use.

#### Models

| Model | Notes |
| :--- | :--- |
| **simba-3.2** | Default. Recommended English model, lowest TTFB and richest expressivity. Curated voice set only. |
| simba-3.0 | Streaming multilingual (English + 6 European locales). Set `LUE_SPEECHIFY_TTS_MODEL` to override. |

`simba-3.2` is English-only: a non-English voice returns HTTP 400. Use `simba-3.0` for other languages.

#### Configuration

| Environment variable | Default | Description |
| :--- | :--- | :--- |
| `SPEECHIFY_API_KEY` | *(required)* | Speechify API key |
| `LUE_SPEECHIFY_TTS_MODEL` | `simba-3.2` | TTS model ID |
| `SPEECHIFY_BASE_URL` | `https://api.speechify.ai` | API base URL |
| `LUE_SPEECHIFY_TTS_MAX_CONCURRENT` | `1` | Max simultaneous requests (see limits below) |
| `LUE_SPEECHIFY_TTS_TEXT_NORMALIZATION` | `False` | Expand numbers/abbreviations before synthesis |
| `LUE_SPEECHIFY_TTS_TIMEOUT` | `30` | Per-request timeout (seconds) |
| `LUE_SPEECHIFY_TTS_MAX_RETRIES` | `3` | Max retries for transient failures |
| `LUE_SPEECHIFY_TTS_RETRY_BASE_DELAY` | `1.0` | Base backoff delay (seconds); `Retry-After` is honoured |

#### Pricing

Billed per character (whitespace and SSML tags are not counted):

| Plan | Rate |
| :--- | :--- |
| Free | 500,000 characters free each month |
| Starter | $10 per 1M characters |
| Pro | $8 per 1M characters |
| Scale | $6 per 1M characters |

For reference, a typical eBook chapter (5,000 words ≈ 30,000 characters) costs approximately **$0.30** on Starter. Sentences already in the TTS cache are free.

#### Limits

| Plan | Requests/second | Simultaneous requests |
| :--- | :--- | :--- |
| Free | 1 (burst 10) | 1 |
| Starter | 20 (burst 60) | 15 |
| Pro | 40 (burst 120) | 30 |

Lue serialises its own requests through a semaphore defaulting to **1**, so the free plan works without hitting `concurrency_limit_reached`. Raise `LUE_SPEECHIFY_TTS_MAX_CONCURRENT` if you are on a paid plan.

#### Limitations

- **Internet required**: Audio generation requires an active internet connection.
- **2000 character limit**: Each request to `/v1/audio/speech` is limited to 2000 characters. Lue automatically chunks longer text at sentence boundaries, concatenates the audio, and offsets the word timings so highlighting stays aligned.
- **English by default**: `simba-3.2` is English-only. Switch `LUE_SPEECHIFY_TTS_MODEL=simba-3.0` for German, Spanish, French, Italian or Brazilian Portuguese.
- **Rate limits**: The free plan allows 1 request/second and 1 simultaneous request. Rate-limit (`429`) responses are retried with exponential backoff, honouring `Retry-After`.
- **Usage costs**: Every uncached sentence is a billed API call. The TTS cache avoids re-generating already-heard sentences.

***

### Google Cloud TTS (Chirp 3: HD)

Google Cloud TTS calls the Cloud Text-to-Speech REST route
`POST https://texttospeech.googleapis.com/v1/text:synthesize`, authenticated
with an **API key** sent as the `key` query parameter. Audio comes back as
base64 `audioContent`, which Lue decodes to MP3. The default voice is
`en-US-Chirp3-HD-Aoede` — a **Chirp 3: HD** voice, Google's most natural
English generation.

#### Setup

1. In the Google Cloud console, enable the **Cloud Text-to-Speech API** for a
   project with billing enabled, then create an **API key** (APIs & Services →
   Credentials → Create credentials → API key). Restrict the key to the
   Text-to-Speech API.
2. Set the key: `export LUE_GOOGLE_TTS_API_KEY='your-key'`
   (`GOOGLE_CLOUD_TTS_API_KEY` is accepted as a fallback.)
3. Install the dependency: `pip install lue[googlecloud]` (or `pip install httpx`)
4. Use with: `lue book.epub --tts google_cloud`

The provider is discovered from its module name (`lue/tts/google_cloud_tts.py`),
so the CLI token is `google_cloud`; its canonical name is `googlecloud`, which
is the key used in `TTS_VOICES` and in Lue's logs. The locale sent to Google
(`languageCode`) is derived from the voice name — `en-GB-Chirp3-HD-Aoede`
becomes `en-GB` — and can be forced with `LUE_GOOGLE_TTS_LANGUAGE_CODE`.

#### Available Voices

Press `V` in the reader to browse the **live** Google catalogue (fetched from
`GET /v1/voices` with the same API key, cached in `voices.json`). It lists
every voice this integration can synthesise — over 2,000 entries across 60+
locales at the time of writing — sorted by locale then name.

The API also returns 30 **bare** Gemini speaker names (`Achernar`, `Aoede`,
`Kore`, …). Those are deliberately excluded from the picker and must not be
used with `--voice`: they require a `modelName` field in the synthesis
request, which Lue does not send, so selecting one would only fail. Every
usable Google voice carries a BCP-47 locale prefix (`en-US-…`, `cmn-CN-…`).

Chirp 3: HD English voices are named `<locale>-Chirp3-HD-<voice>`. Four
English locales are verified with Lue:

| Locale | Example |
| :--- | :--- |
| `en-US` (American English) | `en-US-Chirp3-HD-Aoede` (default) |
| `en-GB` (British English) | `en-GB-Chirp3-HD-Aoede` |
| `en-AU` (Australian English) | `en-AU-Chirp3-HD-Aoede` |
| `en-IN` (Indian English) | `en-IN-Chirp3-HD-Aoede` |

Each locale offers the same 30 voice names, i.e. **120 combinations** — pick a
locale prefix and a name from this table:

| Voice | Voice | Voice |
| :--- | :--- | :--- |
| Achernar | Achird | Algenib |
| Algieba | Alnilam | **Aoede** (default) |
| Autonoe | Callirrhoe | Charon |
| Despina | Enceladus | Erinome |
| Fenrir | Gacrux | Iapetus |
| Kore | Laomedeia | Leda |
| Orus | Puck | Pulcherrima |
| Rasalgethi | Sadachbia | Sadaltager |
| Schedar | Sulafat | Umbriel |
| Vindemiatrix | Zephyr | Zubenelgenubi |

Select a voice with `--voice`, e.g.
`lue book.epub --tts google_cloud --voice en-GB-Chirp3-HD-Kore`, or change the
default in `TTS_VOICES["googlecloud"]`. Google publishes the full voice list
(including other languages) at
<https://cloud.google.com/text-to-speech/docs/chirp3-hd>.

#### Configuration

| Environment variable | Default | Description |
| :--- | :--- | :--- |
| `LUE_GOOGLE_TTS_API_KEY` | *(required)* | Google Cloud API key (restricted to Text-to-Speech) |
| `GOOGLE_CLOUD_TTS_API_KEY` | *(unset)* | Fallback variable read when the one above is empty |
| `LUE_GOOGLE_TTS_LANGUAGE_CODE` | derived from the voice | Forces `languageCode` (e.g. `en-GB`) |
| `LUE_GOOGLE_TTS_BASE_URL` | `https://texttospeech.googleapis.com` | API base URL |
| `LUE_GOOGLE_TTS_MAX_CONCURRENT` | `4` | Max simultaneous requests (1–16) |
| `LUE_GOOGLE_TTS_TIMEOUT` | `90` | Per-request timeout (seconds); a full 5000-byte chunk takes ~35 s to synthesise |
| `LUE_GOOGLE_TTS_MAX_RETRIES` | `3` | Max retries for transient failures |
| `LUE_GOOGLE_TTS_RETRY_BASE_DELAY` | `1.0` | Base backoff delay (seconds); `Retry-After` is honoured |
| `LUE_GOOGLE_TTS_WORD_TIMEPOINTS` | `false` | Opt-in SSML `<mark>` word timing; only Standard, WaveNet, Neural2 and News voices support it |

Chunk size (5000 bytes, see below) lives in `lue/config.py` as
`GOOGLE_TTS_MAX_BYTES`.

#### Pricing

Billed per character sent for synthesis. Spaces and newlines count, and every
SSML tag except `<mark>` counts too (Google's documented rule):

| Model tier | Free monthly | Price after the free tier |
| :--- | :--- | :--- |
| **Chirp 3: HD** (default) | 1 million characters | US$30 per 1 million characters |
| Neural2 / Polyglot | 1 million characters | US$16 per 1 million characters |
| Standard / WaveNet | 4 million characters | US$4 per 1 million characters |
| Studio | 1 million characters | US$160 per 1 million characters |

Billing must be enabled on the project even to use the free tier. For
reference, a typical eBook chapter (5,000 words ≈ 30,000 characters) costs
about **$0.90** with Chirp 3: HD after the free tier. Sentences already in the
TTS cache are not re-billed. Check
<https://cloud.google.com/text-to-speech/pricing> for current rates.

#### Limits

| Limit | Value |
| :--- | :--- |
| Input per request | 5000 **bytes** of UTF-8 text |
| Requests per minute (default project quota) | 1000 |
| Audio encoding | MP3 (`audioEncoding: MP3`) |

Lue measures each chunk after UTF-8 encoding (so accented or CJK text cannot
overflow the byte limit), splits at sentence boundaries, and concatenates the
MP3 segments.

#### Word-level timing

By default the `/v1/text:synthesize` response contains audio only, so Lue uses
its estimated word schedule (approximate). Native word boundaries are available
when **both** of these are true:

1. `LUE_GOOGLE_TTS_WORD_TIMEPOINTS=1` is set, and
2. the selected voice belongs to a family that documents SSML `<mark>`:
   **Standard**, **WaveNet**, **Neural2** or **News**.

```bash
export LUE_GOOGLE_TTS_WORD_TIMEPOINTS=1
lue book.epub --tts google_cloud --voice en-US-Wavenet-D
```

The provider then sends one `v1beta1/text:synthesize` request per chunk with
`enableTimePointing: ["SSML_MARK"]`. The audio **and** the marks come back in
that single response, so word timing adds no second request. Google exempts
`<mark>` tags from billing, but not the rest of the SSML: the `<speak>` wrapper
and XML escaping add a few billable characters per chunk. Chirp 3: HD (the
default voice), Chirp HD, Studio, Polyglot and unknown/new families cannot
return marks even with the flag set — Google either rejects `<mark>` for them
or does not support SSML at all — so they keep the estimated word highlight.

Marks are validated before they are used. A chunk whose marks are missing,
partial, duplicated, out of range, non-finite or non-monotonic is discarded as
a whole (the audio is kept) and the estimator supplies its schedule, so a
Google hiccup costs highlighting precision, never playback. Multi-chunk text
offsets each chunk by the measured duration of the preceding segment.

#### Limitations

- **Native word timing is opt-in and voice-limited**: the default `v1` route
  returns audio only. Native word boundaries need
  `LUE_GOOGLE_TTS_WORD_TIMEPOINTS=1` and a Standard, WaveNet, Neural2 or News
  voice. The shipped default voice (`en-US-Chirp3-HD-Aoede`) cannot return
  marks, so it uses the estimated word highlight (approximate) unless you set
  `LUE_ESTIMATED_WORD_HIGHLIGHT=0` for sentence-level highlighting.
- **Internet and billing required**: every uncached sentence is a billed API
  call, and the project must have billing enabled.
- **5000-byte limit**: handled transparently by chunking, but very long
  sentences are split at whitespace if no sentence boundary fits.
- **Rate limits**: 429 (quota exceeded) and 5xx responses are retried with
  jittered exponential backoff, honouring `Retry-After`; 400/401/403 are
  terminal and surface as an error.
- **Bare Gemini speaker names are not selectable**: `Achernar`, `Aoede`, `Kore`
  and the other 27 bare names are listed by the API but need `modelName` in the
  synthesis request, which this provider does not send. Use the locale-prefixed
  form instead (`en-US-Chirp3-HD-Aoede`), which is what the picker lists.
- **Catalogue needs the same key**: opening `V` on Google Cloud requires
  `LUE_GOOGLE_TTS_API_KEY` (or `GOOGLE_CLOUD_TTS_API_KEY`). Without it the
  overlay names the variable to set; a previously cached list, if any, stays
  selectable.

***

### Helperbird TTS (legacy `tts2.harhara.eu` proxy)

Helperbird TTS talks to the legacy Helperbird speech proxy
(`https://tts2.harhara.eu/tts`) with a plain `GET` request. It requires a
Helperbird API key and an internet connection, and it is a drop-in for the
[MultiTTS](https://github.com/bhikande/MultiTTS) template of the same endpoint,
so existing MultiTTS voice names and speed values keep working.

```text
GET https://tts2.harhara.eu/tts?voice=en-US-AriaNeural&text=Hello&speed=50
```

#### Setup

1. Set your API key: `export HELPERBIRD_API_KEY='your-key'`
2. Install the dependency: `pip install lue[helperbird]` (or `pip install httpx`)
3. Use with: `lue book.epub --tts helperbird`

The synthesis request sends the key in the `X-API-Key` header. If a
deployment rejects custom headers, Lue automatically retries the **synthesis**
call once with the MultiTTS-style `&key=KEY` query parameter and remembers
that choice for the rest of the session.

The **voice catalogue** (`GET /v1/voices`) is deliberately header-only: the
relay authenticates that route exclusively through `X-API-Key` and ignores the
`?key=` parameter, so there is no fallback. Lue never puts the credential in a
URL for this call — a key in a URL can leak into proxy logs, shell history and
error reports. If the relay rejects the header, the picker reports the
authentication failure (naming `HELPERBIRD_API_KEY`) instead of retrying.

#### Available Voices

Press `V` in the reader to browse the relay's **live** catalogue
(`GET /v1/voices`, cached in `voices.json`). The relay forwards Azure's voice
objects, so the list reflects exactly what the proxy exposes; Lue displays the
locale, gender and Azure locale label for each entry. Without
`HELPERBIRD_API_KEY` the overlay names the variable to set; a previously
cached list, if any, stays selectable.

Voices are Microsoft Edge voice names (`en-US-AriaNeural`,
`en-GB-SoniaNeural`, `de-DE-KatjaNeural`, …) — the same list documented in the
[Edge Voices](#edge-voices) section. The proxy decides which ones it exposes.

| Voice | Word timings | Notes |
| :--- | :--- | :--- |
| **en-US-AriaNeural** | ✅ Yes | Default voice; recommended for word-level highlighting |
| **en-US-Ava:DragonHDOmniLatestNeural** | ✅ Yes | DragonHD Omni; expressive voice, still returns word boundaries |
| **en-US-Juno:DragonHDLatestNeural** | ❌ No | DragonHD base; audio only, highlighting is estimated (see below) |
| *any Edge voice name* | Varies | Pass with `--voice`, e.g. `lue book.epub --tts helperbird --voice en-GB-SoniaNeural` |

Timing support is a property of the **voice**, not of the endpoint. Standard
`*Neural` voices and the DragonHD **Omni** voices report real word boundaries;
the DragonHD **base** models (for example `en-US-Juno:DragonHDLatestNeural`)
have no word-boundary event stream, so the server answers with an empty `words`
list. This matches Microsoft's documentation, which lists word boundaries for
DragonHD Omni and not for DragonHD base.

> **Recommendation:** choose `en-US-AriaNeural` or an
> `*:DragonHDOmniLatestNeural` voice when the highlight should follow the speech
> word by word. DragonHD base voices such as
> `en-US-Juno:DragonHDLatestNeural` are best treated as **audio-only**: playback
> is unaffected, but highlighting becomes an estimate.
>
> The estimated word highlight is shown by default (approximate, see the
> README section "Word Highlighting Without Native Timings"). Set
> `LUE_ESTIMATED_WORD_HIGHLIGHT=0` to use sentence-level highlighting for these
> voices. The same estimate applies per sentence when a timing-capable voice
> answers a chunk without word boundaries.

#### Word-level highlighting (opt-in timings)

The proxy exposes per-word timings behind an opt-in flag. Adding
`timings=true` switches the route from raw `audio/mpeg` to a JSON envelope
that carries the audio **and** the word boundaries in a single request:

```json
{
  "audio_base64": "SUQz...",
  "mime": "audio/mpeg",
  "words": [{"word": "Hello", "start_ms": 0, "end_ms": 320}],
  "timings_available": true
}
```

Lue requests this form only when it needs timings (the reader's word-level
highlight path, `generate_audio_with_timing`), so plain playback keeps the
smaller legacy response. One request per chunk produces both artefacts — the
audio is never fetched twice for the same sentence.

A voice without word boundaries (DragonHD base, e.g.
`en-US-Juno:DragonHDLatestNeural`) answers the very same request with the audio
but no words:

```json
{
  "audio_base64": "SUQz...",
  "mime": "audio/mpeg",
  "words": [],
  "timings_available": false
}
```

That is not an error. Lue keeps the audio and spreads the sentence's words
evenly across the measured audio duration (about **0.3 s per word** at the
default speed), so the highlight still advances — just not on the real
boundary. The sentence reads correctly; only the highlight precision changes.

- `timings_available: false` with `words: []` is the server's REST fallback.
  The audio is still used; highlighting degrades to evenly spread timings.
- The flag is never trusted over the payload: `words` is decoded first, so an
  envelope that says `timings_available: false` while still carrying decodable
  words keeps its real boundaries (logged once per voice with the reason
  `flag_false_but_words_present`). A `200` is the final answer for the chunk —
  no second request is billed to "fix" the flag.
- A voice's boundary capability does not change between chunks, so the
  `timings_available: false` warning is emitted **once per voice** per session
  and later chunks log the same detail at DEBUG.
- The JSON route `POST /v1/tts` (body `{"text", "voice", "timings": true}`) is
  a fallback only, used when the legacy GET rejects the flag.
- Chunked input keeps its timeline: later chunks' word timings are offset by
  the preceding audio duration, and server offsets are used verbatim (a
  backend seam shift such as `-80ms` is preserved, with negatives clamped to
  zero).

#### Configuration

| Environment variable | Default | Description |
| :--- | :--- | :--- |
| `HELPERBIRD_API_KEY` | *(required)* | Helperbird API key |
| `HELPERBIRD_BASE_URL` | `https://tts2.harhara.eu` | API base URL (a trailing `/tts` is tolerated) |
| `HELPERBIRD_TTS_VOICE` | `en-US-AriaNeural` | Default voice; `--voice` overrides it |
| `LUE_HELPERBIRD_TTS_SPEED` | `50` | The endpoint's own speed slider, **0-100** (see below) |
| `HELPERBIRD_TTS_TIMEOUT` | `30` | Per-request timeout (seconds, 5s floor) |
| `LUE_HELPERBIRD_TTS_MAX_RETRIES` | `3` | Max retries for transient failures |
| `LUE_HELPERBIRD_TTS_RETRY_BASE_DELAY` | `1.0` | Base backoff delay (seconds) |

> **`--speed` does not change the synthesis speed here.** Lue's `--speed` is
> applied at playback time with an ffmpeg `atempo` filter, so it never reaches
> the provider. The server-side speed is `LUE_HELPERBIRD_TTS_SPEED` (default
> `50`, the neutral value used by the MultiTTS template).

#### Limitations

- **Timings are opt-in, and per-voice**: word-level highlighting uses the
  `timings=true` JSON response. A deployment that ignores the flag (or answers
  `timings_available: false`) still returns usable audio, but highlighting
  degrades to evenly spread timings. Voices without word boundaries — DragonHD
  base, e.g. `en-US-Juno:DragonHDLatestNeural` — always take this path; use
  `en-US-AriaNeural` or a `*:DragonHDOmniLatestNeural` voice for true
  word-level highlighting.
- **Internet required**: Audio generation requires an active internet connection.
- **Text travels in the URL**: Lue chunks longer input (800 characters by default) so the request line stays within common proxy limits, then concatenates the MP3 segments.
- **Strict audio validation**: a `200` response that is not MP3/MP4 audio (for example an HTML error page) is rejected instead of being written as a playable file.
- **Unofficial endpoint**: the proxy is not operated by Lue; availability, voice list and pricing are outside Lue's control.

