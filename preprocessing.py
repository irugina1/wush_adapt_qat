import os
from typing import Dict

import transformers

# LLAMA2_PROMPT_START_WRAPPER = "<s>[INST] "
# LLAMA2_PROMPT_END_WRAPPER = " [/INST]"
# LLAMA2_RESPONSE_START_WRAPPER = ""
# LLAMA2_RESPONSE_END_WRAPPER = "</s>"
#
# LLAMA3_PROMPT_START_WRAPPER = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
# LLAMA3_PROMPT_END_WRAPPER = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
# LLAMA3_RESPONSE_START_WRAPPER = ""
# LLAMA3_RESPONSE_END_WRAPPER = "<|eot_id|>"
#
#
# def get_model_special_tokens(model_name):
#     model_name = model_name.lower()
#     if "llama-3" in model_name:
#         prompt_start_wrapper = LLAMA3_PROMPT_START_WRAPPER
#         prompt_end_wrapper = LLAMA3_PROMPT_END_WRAPPER
#         response_start_wrapper = LLAMA3_RESPONSE_START_WRAPPER
#         response_end_wrapper = LLAMA3_RESPONSE_END_WRAPPER
#     elif "llama-2" in model_name.lower():
#         prompt_start_wrapper = LLAMA2_PROMPT_START_WRAPPER
#         prompt_end_wrapper = LLAMA2_PROMPT_END_WRAPPER
#         response_start_wrapper = LLAMA2_RESPONSE_START_WRAPPER
#         response_end_wrapper = LLAMA2_RESPONSE_END_WRAPPER
#     else:
#         raise ValueError(f"Presets missing for prompting model {model_name}")
#
#     return prompt_start_wrapper, prompt_end_wrapper, response_start_wrapper, response_end_wrapper
#
#
# model_name = os.environ.get("MODEL", "")
# if not model_name:
#     print(
#         "preprocessing.py: Warning: MODEL environment variable not set. Defaulting to 'llama-2' for preprocessor...")
# PROMPT_START_WRAPPER, PROMPT_END_WRAPPER, RESPONSE_START_WRAPPER, RESPONSE_END_WRAPPER = get_model_special_tokens(
#     model_name or "llama-2")


tokenizer_cache = {}


def get_tokenizer(model_name=None):
    if model_name is None:
        model_name = os.environ.get("MODEL", "")
    assert model_name, "either pass model_name or set MODEL environment variable"
    if model_name not in tokenizer_cache:
        tokenizer_cache[model_name] = transformers.AutoTokenizer.from_pretrained(model_name)
    return tokenizer_cache[model_name]


def _template_kwargs(tokenizer):
    """Hybrid thinking templates (Qwen3-32B & co.: the template reads
    `enable_thinking`) are rendered in NON-thinking mode for distillation: the
    responses in the healing data carry no reasoning, and with thinking on the
    template puts an empty <think></think> block INSIDE the response, i.e. the
    student would be trained to close a think block right after opening it.
    With enable_thinking=False the empty block is part of the (masked) prompt
    and the response is the plain answer, matching the teacher's non-thinking
    distribution. Templates that ignore the flag (Llama, the always-thinking
    Qwen3-*-Thinking models) get no kwarg. QLLMT_ENABLE_THINKING=1 opts out."""
    template = getattr(tokenizer, 'chat_template', None) or ''
    if 'enable_thinking' in template and os.environ.get('QLLMT_ENABLE_THINKING', '0') != '1':
        return {'enable_thinking': False}
    return {}


def chat_preprocess(text_prompt, text_response, tokenizer):
    kwargs = _template_kwargs(tokenizer)
    prompt = tokenizer.apply_chat_template(
        conversation=[
            # {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": text_prompt},
            # {"role": "assistant", "content": "The capital of France is Paris."},
        ],
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    )
    prompt_response = tokenizer.apply_chat_template(
        conversation=[
            # {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": text_prompt},
            {"role": "assistant", "content": text_response},
        ],
        tokenize=False,
        add_generation_prompt=False,
        **kwargs,
    )
    for i in range(len(prompt)):
        assert prompt[i] == prompt_response[i], f"Prompt mismatch at index {i}: {prompt[:i]} != {prompt_response[:i]}"
    response = prompt_response[len(prompt):]
    return {
        "prompt": prompt,
        "response": response,
    }


# ps_cache = {}
#
#
# def get_chat_response_prefix_suffix(tokenizer):
#     if tokenizer.name_or_path in ps_cache:
#         return ps_cache[tokenizer.name_or_path]
#     prompt = tokenizer.apply_chat_template(
#         conversation=[
#             {"role": "user", "content": "$"},
#         ],
#         tokenize=False,
#         add_generation_prompt=True,
#     )
#     prompt_response = tokenizer.apply_chat_template(
#         conversation=[
#             {"role": "user", "content": "$"},
#             {"role": "assistant", "content": "$"},
#         ],
#         tokenize=False,
#         add_generation_prompt=False,
#     )
#     for i in range(len(prompt)):
#         assert prompt[i] == prompt_response[i], f"Prompt mismatch at index {i}: {prompt[:i]} != {prompt_response[:i]}"
#     response = prompt_response[len(prompt):]
#     response_split = response.split("$")
#     assert len(response_split) == 2, f"Response split length is not 2: {response_split}"
#     ps_cache[tokenizer.name_or_path] = response_split
#     return response_split[0], response_split[1]


# def chat_response_strip(text, tokenizer=None, model_name=None):
#     if tokenizer is None:
#         tokenizer = get_tokenizer(model_name=model_name)
#     prefix, suffix = get_chat_response_prefix_suffix(tokenizer)
#
#     return text[len(prefix): -len(suffix)].strip()


def gsm8k_preprocessing_function(inp: Dict) -> Dict:
    try:
        if 'input' not in inp:
            inp['input'] = inp['question']
        if 'output' not in inp:
            inp['output'] = inp['answer']
    except Exception as e:
        raise ValueError(f"Unable to extract prompt/response from {inp}") from e
    return chat_preprocess(inp['input'], inp['output'], get_tokenizer())


def sql_preprocessing_function(inp: Dict) -> Dict:
    """Split out prompt/response from text."""
    try:
        if 'input' not in inp:
            inp['input'] = inp['messages'][0]['content']
        if 'output' not in inp:
            inp['output'] = inp['messages'][1]['content']
    except Exception as e:
        raise ValueError(
            f"Unable to extract prompt/response from 'text'={inp['text']}"
        ) from e
    return chat_preprocess(inp['input'], inp['output'], get_tokenizer())


VIGGO_PROMPT = ''.join([
    "Given a target sentence construct the underlying meaning representation of the input sentence as a single function with attributes and attribute values. ",
    "This function should describe the target string accurately and the function must be one of the following ['inform', 'request', 'give_opinion', 'confirm', 'verify_attribute', 'suggest', 'request_explanation', 'recommend', 'request_attribute']. ",
    "The attributes must be one of the following: ['name', 'exp_release_date', 'release_year', 'developer', 'esrb', 'rating', 'genres', 'player_perspective', 'has_multiplayer', 'platforms', 'available_on_steam', 'has_linux_release', 'has_mac_release', 'specifier']",
    "\n\n### Target sentence:\n{target}"
])


def viggo_preprocessing_function(inp: Dict) -> Dict:
    try:
        if 'input' not in inp:
            inp['input'] = inp['target']
        if 'output' not in inp:
            inp['output'] = inp['meaning_representation']
        prompt = VIGGO_PROMPT.format(target=inp['input'])
        response = inp['output']
    except Exception as e:
        raise ValueError(f"Unable to extract prompt/response from {inp}") from e
    return chat_preprocess(prompt, response, get_tokenizer())


def _thinking_chat_preprocess(text_prompt, text_response, name):
    """chat_preprocess for OpenMathReasoning-style data, whose responses carry
    their own <think>...</think> block: the Qwen3 template must render in
    thinking mode (QLLMT_ENABLE_THINKING=1). The default non-thinking
    rendering (_template_kwargs) injects an empty think block into the masked
    prompt — chat_preprocess's prefix assert then fires; turn that into an
    actionable error instead of training/evaluating on a broken format."""
    try:
        rendered = chat_preprocess(text_prompt, text_response, get_tokenizer())
    except AssertionError as e:
        raise ValueError(
            f'{name}: prompt/response render mismatch — for hybrid-thinking '
            f'templates this means non-thinking mode; OpenMathReasoning '
            f'training and its evals need QLLMT_ENABLE_THINKING=1.') from e
    if '</think>' in rendered['prompt']:
        raise ValueError(
            f'{name}: the chat template rendered a closed <think> block into the '
            f'prompt (non-thinking mode). OpenMathReasoning training and its evals '
            f'need QLLMT_ENABLE_THINKING=1.')
    return rendered


def omr_preprocessing_function(inp: Dict) -> Dict:
    """nvidia/OpenMathReasoning subset from omr_prepare.py: problem -> R1 CoT
    trace (the trace ends with the \\boxed final answer)."""
    try:
        if 'input' not in inp:
            inp['input'] = inp['problem']
        if 'output' not in inp:
            inp['output'] = inp['generated_solution']
    except Exception as e:
        raise ValueError(f"Unable to extract prompt/response from {inp}") from e
    return _thinking_chat_preprocess(inp['input'], inp['output'], 'omr')


def math500_preprocessing_function(inp: Dict) -> Dict:
    """HuggingFaceH4/MATH-500 eval prompts for OpenMathReasoning-trained
    models (eval-only: batch_eval passes {'input': problem, 'output': ''})."""
    try:
        if 'input' not in inp:
            inp['input'] = inp['problem']
        if 'output' not in inp:
            inp['output'] = ''
    except Exception as e:
        raise ValueError(f"Unable to extract prompt from {inp}") from e
    return _thinking_chat_preprocess(inp['input'], inp['output'], 'math500')


def openpb_preprocessing_function(inp: Dict) -> Dict:
    """mlabonne/open-perfectblend (ShareGPT format: conversations/from/value).
    First human turn is the prompt, the following gpt turn the response;
    later turns are dropped (single-turn distillation, like the other tasks)."""
    try:
        conv = inp['conversations']
        prompt = next(t['value'] for t in conv if t['from'] == 'human')
        response = next(t['value'] for t in conv if t['from'] == 'gpt')
    except (KeyError, StopIteration) as e:
        raise ValueError(f"Unable to extract prompt/response from {inp}") from e
    return chat_preprocess(prompt, response, get_tokenizer())
