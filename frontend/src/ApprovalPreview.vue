<script setup lang="ts">
import { AlertTriangle } from 'lucide-vue-next'
import { computed } from 'vue'
import {
  buildApprovalPreviewView,
  isWideApprovalPreviewRow,
} from './session/approvals'

const props = defineProps<{ preview: Record<string, unknown> }>()
const approvalPreview = computed(() => buildApprovalPreviewView(props.preview))
</script>

<template>
  <dl v-if="approvalPreview.rows.length" class="agent-approval-preview num">
    <div
      v-for="row in approvalPreview.rows"
      :key="row.key"
      class="agent-approval-row"
      :class="{ 'is-wide': isWideApprovalPreviewRow(row) }"
      :data-preview-key="row.key"
    >
      <dt>{{ row.label }}</dt>
      <dd>
        <ul v-if="row.chips?.length" class="agent-approval-chips" role="list">
          <li
            v-for="(chip, idx) in row.chips"
            :key="`${row.key}-${idx}`"
            class="agent-approval-chip"
          >
            {{ chip }}
          </li>
        </ul>
        <span v-else>{{ row.text }}</span>
      </dd>
    </div>
  </dl>

  <dl
    v-if="approvalPreview.slotComparison"
    class="agent-approval-slot-compare num"
    data-approval-slot-compare="true"
  >
    <div
      class="agent-approval-slot-box is-original"
      data-slot-role="original"
      data-preview-key="原时段"
    >
      <dt>{{ approvalPreview.slotComparison.originalLabel }}</dt>
      <dd>{{ approvalPreview.slotComparison.originalText }}</dd>
    </div>
    <div
      class="agent-approval-slot-box is-next"
      data-slot-role="next"
      data-preview-key="新时段"
    >
      <dt>{{ approvalPreview.slotComparison.nextLabel }}</dt>
      <dd>{{ approvalPreview.slotComparison.nextText }}</dd>
    </div>
  </dl>

  <dl
    v-if="approvalPreview.impactRow"
    class="agent-approval-impact num"
    data-preview-key="时间影响"
  >
    <div class="agent-approval-row is-wide">
      <dt>{{ approvalPreview.impactRow.label }}</dt>
      <dd>{{ approvalPreview.impactRow.text }}</dd>
    </div>
  </dl>

  <div
    v-if="approvalPreview.availabilityWarning"
    class="agent-approval-availability-warning"
    data-approval-availability-warning="true"
    data-preview-key="在租状态"
    role="note"
    aria-label="在租状态提示"
  >
    <AlertTriangle :size="14" aria-hidden="true" />
    <div class="agent-approval-availability-copy">
      <strong>在租状态</strong>
      <span>{{ approvalPreview.availabilityWarning }}</span>
    </div>
  </div>
</template>
