<script setup lang="ts">
import {
  AlertTriangle,
  BookMarked,
  ExternalLink,
  ShieldCheck,
} from 'lucide-vue-next'
import { computed, onBeforeUnmount, ref, useId } from 'vue'
import {
  formatEvidenceDateLabel,
  formatRetrievalMeta,
  safeEvidenceUrl,
  type KnowledgeToolResultView,
} from './evidence'

const props = defineProps<{
  result: KnowledgeToolResultView
}>()

const cardPrefix = useId()
const highlightedId = ref<string | null>(null)
let highlightTimer: ReturnType<typeof setTimeout> | null = null

const metaChips = computed(() =>
  formatRetrievalMeta({
    retrieval_mode: props.result.retrievalMode,
    embedding_backend: props.result.embeddingBackend,
    reranked: props.result.reranked,
  }),
)

const verifiedCitations = computed(() =>
  props.result.kind === 'result'
    ? props.result.assessment.verifiedCitations
    : [],
)

const citedIdSet = computed(
  () => new Set(verifiedCitations.value.map((item) => item.id)),
)

const answerPanelClass = computed(() => {
  if (props.result.kind === 'generation_error') return 'is-error'
  return `is-${props.result.assessment.mode}`
})

function evidenceDomId(id: string): string {
  return `${cardPrefix}-ev-${encodeURIComponent(id)}`
}

function jumpToEvidence(id: string) {
  highlightedId.value = id
  if (highlightTimer) clearTimeout(highlightTimer)
  highlightTimer = setTimeout(() => {
    if (highlightedId.value === id) highlightedId.value = null
  }, 2200)
  if (typeof document !== 'undefined') {
    const el = document.getElementById(evidenceDomId(id))
    el?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    el?.focus({ preventScroll: true })
  }
}

onBeforeUnmount(() => {
  if (highlightTimer) {
    clearTimeout(highlightTimer)
    highlightTimer = null
  }
})
</script>

<template>
  <article class="v2-kbr-card" aria-label="租房知识检索结果">
    <header class="v2-kbr-head">
      <div class="v2-kbr-badges">
        <span class="v2-meta-chip">
          地区：{{ result.region || '全国/默认' }}
        </span>
        <span class="v2-meta-chip">基准日：{{ result.asOf }}</span>
        <span v-for="chip in metaChips" :key="chip" class="v2-meta-chip">
          {{ chip }}
        </span>
      </div>
      <p class="v2-kbr-query">检索问题：{{ result.query }}</p>
    </header>

    <section
      class="v2-kbr-answer"
      :class="answerPanelClass"
      :role="
        result.kind === 'result' && result.assessment.mode === 'verified'
          ? 'region'
          : 'note'
      "
    >
      <div class="v2-kbr-answer-head">
        <ShieldCheck
          v-if="
            result.kind === 'result' && result.assessment.mode === 'verified'
          "
          :size="15"
          aria-hidden="true"
        />
        <AlertTriangle v-else :size="15" aria-hidden="true" />
        <strong>
          {{
            result.kind === 'generation_error'
              ? '综合生成失败'
              : result.assessment.title
          }}
        </strong>
        <span
          v-if="result.kind === 'generation_error' && result.errorCode"
          class="v2-id-chip"
        >
          {{ result.errorCode }}
        </span>
      </div>

      <template v-if="result.kind === 'generation_error'">
        <p class="v2-kbr-notice">{{ result.message }}</p>
        <p class="v2-kbr-notice-sub">
          已保留本次检索到的 {{ result.evidence.length }} 条本地证据片段供核对。
        </p>
      </template>

      <template v-else>
        <p v-if="result.assessment.notice" class="v2-kbr-notice">
          {{ result.assessment.notice }}
        </p>

        <p
          v-if="
            result.assessment.mode === 'verified' &&
            result.assessment.answerText
          "
          class="v2-kbr-answer-text"
        >
          {{ result.assessment.answerText }}
        </p>

        <p
          v-if="result.assessment.unverifiedCitationIds.length > 0"
          class="v2-kbr-unverified"
        >
          未能核对的引用标识（{{
            result.assessment.unverifiedCitationIds.length
          }}
          条）：{{ result.assessment.unverifiedCitationIds.join('、') }}
        </p>

        <div v-if="verifiedCitations.length > 0" class="v2-kbr-citations">
          <span class="v2-kbr-citations-label">可核对引用：</span>
          <div class="v2-kbr-citation-list">
            <button
              v-for="(cite, idx) in verifiedCitations"
              :key="cite.id"
              type="button"
              class="v2-kbr-cite-chip"
              @click="jumpToEvidence(cite.id)"
            >
              <span class="v2-kbr-cite-num">[{{ idx + 1 }}]</span>
              <span>
                《{{ cite.title }}》{{
                  cite.article ? `· ${cite.article}` : ''
                }}
              </span>
            </button>
          </div>
        </div>
      </template>
    </section>

    <section class="v2-kbr-ev-section">
      <div class="v2-kbr-ev-subhead">
        <h4>证据片段（{{ result.evidence.length }} 条）</h4>
        <span class="v2-kbr-ev-note">引用以租房法规库与工作区文档原文为准</span>
      </div>

      <div
        v-if="result.evidence.length === 0"
        class="v2-kbr-empty"
        role="status"
      >
        <BookMarked :size="16" aria-hidden="true" />
        <span>未检索到相关证据片段。</span>
      </div>

      <ol v-else class="v2-kbr-ev-list" role="list">
        <li
          v-for="item in result.evidence"
          :id="evidenceDomId(item.id)"
          :key="item.id"
          tabindex="-1"
          class="v2-kbr-ev-item"
          :class="{
            'is-cited': citedIdSet.has(item.id),
            'is-highlighted': highlightedId === item.id,
          }"
          :data-evidence-id="item.id"
        >
          <header class="v2-kbr-ev-head">
            <div class="v2-kbr-badges">
              <span
                class="v2-kbr-source-badge"
                :class="
                  item.source_kind === 'official' ? 'is-official' : 'is-doc'
                "
              >
                {{ item.source_label }}
              </span>
              <span
                v-if="citedIdSet.has(item.id)"
                class="v2-meta-chip is-success"
              >
                回答已引用
              </span>
              <span v-if="item.scope" class="v2-meta-chip">
                {{ item.scope }}
              </span>
            </div>
            <code class="v2-id-chip">{{ item.id }}</code>
          </header>

          <h5 class="v2-kbr-ev-title">
            《{{ item.title }}》
            <span v-if="item.article" class="v2-kbr-ev-article">
              {{ item.article }}
            </span>
          </h5>

          <p class="v2-kbr-ev-meta">
            <span>地区：{{ item.region }}</span>
            <span aria-hidden="true">·</span>
            <span>{{ formatEvidenceDateLabel(item) }}</span>
          </p>

          <p class="v2-kbr-ev-text">{{ item.text }}</p>

          <a
            v-if="safeEvidenceUrl(item)"
            :href="safeEvidenceUrl(item)!"
            target="_blank"
            rel="noopener noreferrer"
            class="v2-listing-link v2-kbr-ev-link"
          >
            <span>查看官方来源</span>
            <ExternalLink :size="12" aria-hidden="true" />
          </a>
        </li>
      </ol>
    </section>
  </article>
</template>

<style scoped>
.v2-kbr-card {
  display: grid;
  gap: 0.65rem;
  min-width: 0;
  max-width: 100%;
  padding: 0.82rem 0.9rem;
  border: 1px solid var(--border);
  border-radius: 14px;
  background: var(--surface);
  box-shadow: var(--card-shadow);
  overflow-wrap: anywhere;
}

.v2-kbr-head {
  display: grid;
  gap: 0.35rem;
  min-width: 0;
}

.v2-kbr-badges {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.32rem;
  min-width: 0;
}

.v2-kbr-query {
  margin: 0;
  color: var(--ink);
  font-size: 0.86rem;
  font-weight: 600;
  line-height: 1.45;
}

.v2-kbr-answer {
  display: grid;
  gap: 0.42rem;
  padding: 0.66rem 0.78rem;
  border: 1px solid var(--border);
  border-radius: 12px;
  background: var(--surface-subtle);
  color: var(--secondary);
  font-size: 0.82rem;
  line-height: 1.5;
}

.v2-kbr-answer.is-verified {
  border-color: var(--success-border);
  background: var(--success-soft);
  color: var(--ink);
}

.v2-kbr-answer.is-verified .v2-kbr-answer-head {
  color: var(--success);
}

.v2-kbr-answer.is-model_not_configured,
.v2-kbr-answer.is-insufficient,
.v2-kbr-answer.is-unverified {
  border-color: var(--warning-border);
  background: var(--warning-soft);
  color: var(--warning-text);
}

.v2-kbr-answer.is-error {
  border-color: var(--error-border);
  background: var(--error-soft);
  color: var(--error-text);
}

.v2-kbr-answer-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.35rem;
}

.v2-kbr-answer-text,
.v2-kbr-notice,
.v2-kbr-notice-sub,
.v2-kbr-unverified {
  margin: 0;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.v2-kbr-notice-sub {
  font-size: 0.76rem;
  opacity: 0.9;
}

.v2-kbr-unverified {
  font-size: 0.76rem;
  font-weight: 600;
}

.v2-kbr-citations {
  display: grid;
  gap: 0.28rem;
}

.v2-kbr-citations-label {
  font-size: 0.74rem;
  font-weight: 600;
  color: var(--secondary);
}

.v2-kbr-citation-list {
  display: flex;
  flex-wrap: wrap;
  gap: 0.32rem;
}

.v2-kbr-cite-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.26rem;
  max-width: 100%;
  padding: 0.22rem 0.54rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-pill);
  background: var(--canvas);
  color: var(--ink);
  font: inherit;
  font-size: 0.73rem;
  font-weight: 560;
  cursor: pointer;
  overflow-wrap: anywhere;
  text-align: left;
}

.v2-kbr-cite-chip:hover {
  border-color: var(--brand-border);
  color: var(--brand-text);
}

.v2-kbr-cite-num {
  color: var(--brand-text);
  font-weight: 700;
  flex: none;
}

.v2-kbr-ev-section {
  display: grid;
  gap: 0.45rem;
  min-width: 0;
}

.v2-kbr-ev-subhead {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.25rem 0.6rem;
}

.v2-kbr-ev-subhead h4 {
  margin: 0;
  font-size: 0.82rem;
  color: var(--ink);
}

.v2-kbr-ev-note {
  font-size: 0.72rem;
  color: var(--muted);
}

.v2-kbr-empty {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.58rem 0.72rem;
  border: 1px dashed var(--border);
  border-radius: 10px;
  color: var(--secondary);
  font-size: 0.8rem;
}

.v2-kbr-ev-list {
  display: grid;
  gap: 0.46rem;
  margin: 0;
  padding: 0;
  list-style: none;
  min-width: 0;
}

.v2-kbr-ev-item {
  display: grid;
  gap: 0.3rem;
  min-width: 0;
  padding: 0.62rem 0.76rem;
  border: 1px solid var(--border);
  border-radius: 12px;
  background: var(--canvas);
  transition:
    border-color var(--transition),
    box-shadow var(--transition);
}

.v2-kbr-ev-item.is-cited {
  border-color: var(--success-border);
}

.v2-kbr-ev-item.is-highlighted {
  border-color: var(--brand);
  box-shadow: 0 0 0 2px var(--brand-soft);
}

.v2-kbr-ev-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.32rem 0.5rem;
}

.v2-kbr-source-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.08rem 0.46rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-pill);
  font-size: 0.71rem;
  font-weight: 650;
}

.v2-kbr-source-badge.is-official {
  border-color: var(--brand-border);
  background: var(--brand-soft);
  color: var(--brand-text);
}

.v2-kbr-source-badge.is-doc {
  border-color: var(--success-border);
  background: var(--success-soft);
  color: var(--success);
}

.v2-kbr-ev-title {
  margin: 0;
  color: var(--ink);
  font-size: 0.84rem;
  line-height: 1.4;
}

.v2-kbr-ev-article {
  color: var(--secondary);
  font-weight: 500;
  margin-left: 0.25rem;
}

.v2-kbr-ev-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.2rem 0.4rem;
  margin: 0;
  color: var(--muted);
  font-size: 0.73rem;
}

.v2-kbr-ev-text {
  margin: 0;
  color: var(--secondary);
  font-size: 0.8rem;
  line-height: 1.5;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.v2-kbr-ev-link {
  width: fit-content;
  font-size: 0.75rem;
}
</style>
