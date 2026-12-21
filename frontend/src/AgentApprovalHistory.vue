<script setup lang="ts">
import { computed } from 'vue'
import AgentApprovalCard from './AgentApprovalCard.vue'
import type { PendingAction } from './agent'

const props = defineProps<{
  sessionId: string
  workspaceId: string
  records: PendingAction[]
}>()

const decisions = computed(() =>
  props.records
    .filter(
      (record) =>
        record.session_id === props.sessionId &&
        record.workspace_id === props.workspaceId &&
        ['approved', 'rejected', 'failed'].includes(record.status),
    )
    .sort((a, b) =>
      (b.resolved_at ?? b.created_at).localeCompare(
        a.resolved_at ?? a.created_at,
      ),
    ),
)
</script>

<template>
  <details v-if="decisions.length" class="approval-history">
    <summary>审批记录（{{ decisions.length }}）</summary>
    <div class="approval-records" tabindex="0">
      <AgentApprovalCard
        v-for="record in decisions"
        :key="record.id"
        history
        :action="record"
        :session-id="sessionId"
        :pending-action="null"
        :resolved-actions="{}"
        :approval-busy-by-id="{}"
        :approval-error-by-id="{}"
        busy
      />
    </div>
  </details>
</template>

<style scoped>
.approval-history {
  flex: none;
  border-bottom: 1px solid var(--lgEdge);
}
.approval-history summary {
  cursor: pointer;
  padding: 0.65rem 1rem;
  font-size: 0.85rem;
  font-weight: 600;
}
.approval-records {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.65rem;
  padding: 0 0.8rem 0.8rem;
  max-height: 40dvh;
  overflow: auto;
  overscroll-behavior: contain;
}
</style>
