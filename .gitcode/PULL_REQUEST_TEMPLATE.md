<!--
PR template update date: 20260203
-->

# [Merge Source]

> <font color="red">**If there is a community issue, link to the issue**</font>\
> <font color="red">**Do not include internal process information (requirement links, problem tickets, internal issues, and so on)**</font>

- [ ] Requirement
- [ ] Problem ticket
- [ ] Issue/work order
- [ ] Refactoring and optimization
- [ ] Documentation update

# [Modification Plan]

> Describe the specific implementation of the changes, including which components interact with each other. You can list them as 1, 2, 3, ...\
> For PRs of the requirement or refactoring type, add a detailed design document (describing upstream and downstream component relationships, sequence diagrams, class diagrams, DFX capabilities, and so on)

# [Documentation Changes]

> Confirm whether documentation changes are involved. If so, reflect them in the PR and briefly describe the changes. If not, fill in "Not applicable"

# [Interface Changes]

> Confirm whether interface changes across code repositories or visible to customers are involved. If so, describe the interfaces and the corresponding changes in detail and reflect them in the documentation. If not, fill in "Not applicable"

# [Functional Verification]

> Describe the test scenarios and test methods. If the test method differs from conventional unit tests, describe your test steps in detail\
> Confirm whether new or changed content has new or adapted UT test cases, and add self-verification screenshots for the tests

# [Checklist]

> The PR submitter performs a full self-check of the following Checklist items, and changes [ ] to [x] for items that pass or do not apply

- [ ] Code comments are complete and error logs are recorded correctly
- [ ] The code implementation validates return values, null pointers, and so on
- [ ] The PR title uses the type labels correctly, such as feat, fix, refactor, docs, test, and so on
- [ ] The PR continuous integration (CI) pipeline passes and the code check has no exceptions
